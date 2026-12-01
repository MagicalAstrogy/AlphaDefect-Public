"""Confirm actual episode-boundary process replacements in the two CPU collector journals."""
import json
from pathlib import Path
import subprocess
import sys
import time
from observe import here,t,root,remote,save,out
run=root/'python/runs/forestcraft_colab'
def read(p):return json.loads(p.read_text())
code=r"""
import json,os,re,subprocess,time
from pathlib import Path
unit='forestcraft-'+host+'-collector.service'
assert Path('/proc/sys/kernel/random/boot_id').read_text().strip()==boot
result=subprocess.run(['sudo','-n','journalctl','-b','-u',unit,'--since','@'+str(int(start)),'-g','Simulator [0-9]+ replaced by [0-9]+ at episode reset','-n','30','--no-pager','-o','json'],capture_output=True,timeout=18)
result.check_returncode();items=[]
pat=re.compile(r'Simulator (\d+) replaced by (\d+) at episode reset, anonymous memory (\d+) MiB')
for l in result.stdout.splitlines():
 try:j=json.loads(l)
 except ValueError:continue
 hit=pat.search(j.get('MESSAGE',''))
 if hit and int(hit[3])>=threshold:
  items.append(dict(old=int(hit[1]),new=int(hit[2]),rss_mib=int(hit[3]),seen_at=int(j['__REALTIME_TIMESTAMP'])/1e6))
pid=int(subprocess.check_output(['systemctl','show',unit,'-p','MainPID','--value']))
env=(Path('/proc')/str(pid)/'environ').read_bytes().split(bytes(1))
cap=next((x.partition(b'=')[2].decode() for x in env if x.startswith(b'STS2_ACTOR_ENGINE_RECYCLE_MIB=')),None)
status=json.loads(Path('/content/sv_rl/runs/collector/collector.json').read_text())
print(json.dumps(dict(boot=boot,owner=pid,cap=cap,events=items,actor_restarts=status['restarts'],version=status['version'],alive=status['alive'],at=time.time())))
"""
def main():
 wait={'aws':here/'started.json','gce':t/'arrow-release/gce-process.json'}
 while not read(run/'archetypes_state.json')['mastered'] and wait:
  for node,path in list(wait.items()):
   if not path.exists():continue
   prior=read(path)
   try:
    vals=dict(host=node,boot=prior['boot'],start=prior.get('at',prior.get('time')),threshold=800)
    q=json.loads(remote(node,'\n'.join(k+'='+repr(v) for k,v in vals.items())+'\n'+code,timeout=25))
    if q['cap']=='800' and q['events'] and q['alive']==(2 if node=='aws' else 3):
     save(here/(node+'-actual-recycles.json'),q);save(out/(node+'-actual-recycles.json'),q);del wait[node]
   except (RuntimeError,ValueError,subprocess.SubprocessError,OSError):pass
  if wait:time.sleep(60)
if __name__=='__main__':main()

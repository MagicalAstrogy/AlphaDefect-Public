"""Roll one collector at a time, keeping the single existing learner and other collectors available."""
import os
import argparse,json,shlex,subprocess,time
from pathlib import Path
from stage import ssh as cmd, d, meta as m, remote

PROJECT_ROOT = Path(
    os.environ.get("FORESTCRAFT_PROJECT_ROOT") or Path(__file__).resolve().parents[4]
).expanduser().resolve()

ranks={'sv-elf-cpu':(100,2),'sv-elf-cpu2':(200,2),'sv-elf-cpu3':(300,2),'gce':(500,3),'aws':(600,2)}
new='/content/sv_rl/ritsu-06161/release/game-v0.114.0/tools/remote/remote_actors.py'
old='game-v0.114.0/tools/remote/remote_actors.py'
root=PROJECT_ROOT / "python/runs/forestcraft_colab/ritsulib_0.6.16.1"
root.mkdir(parents=True,exist_ok=True)
def write(path,data):
 tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(data,indent=2)+'\n');tmp.replace(path)
def latest():
 code="""import json
from pathlib import Path
p=Path('/content/sv_rl');pid=(p/'forestcraft-job.pid').read_text().strip();arg=Path(f'/proc/{pid}/cmdline').read_bytes().split(bytes(1))
assert any(x.endswith(b'/train_defect.py') for x in arg)
with (p/'runs/forestcraft/log.jsonl').open('rb') as f:
 f.seek(-160000,2);r=json.loads(f.read().splitlines()[-1])
print(json.dumps({k:r[k] for k in ('version','time','total_steps','rank_lag','remote_used','remote_bad')}))
"""
 return json.loads(remote('sv-elf',code,timeout=22))
def rollout(node):
 rank,n=ranks[node];receipt=root/(node+'.json')
 if receipt.is_file():
  done=json.loads(receipt.read_text())
  if done.get('accepted') and live(node)['path']==new:return done
 point=latest();watermark=point['version']
 if not (root/'before-end.json').exists():write(root/'before-end.json',point)
 hdr="node="+repr(node)+"; rank="+str(rank)+"; n="+str(n)+"; new="+repr(new)+"; revision="+repr(m['bundle'])+"\n"
 common=hdr+"""
import fcntl,hashlib,json,os,shlex,signal,subprocess,sys,time
from pathlib import Path
b=Path('/content/sv_rl');w=b/'ritsu-06161'
assert json.loads((w/'staged.json').read_text())['bundle']==revision
assert Path(new).is_file()
managed=node in ('gce','aws')
unit='forestcraft-'+node+'-collector.service'
pf=b/'collector.pid'
pid=int(subprocess.check_output(['systemctl','show',unit,'-p','MainPID','--value'])) if managed else int(pf.read_text())
proc=Path(f'/proc/{pid}');a=[os.fsdecode(s) for s in (proc/'cmdline').read_bytes().split(bytes(1)) if s]
entry=next(s for s in a if s.endswith('/remote_actors.py'))
assert int(a[a.index('--rank0')+1])==rank and int(a[a.index('--actors')+1])==n and a[a.index('--envs')+1]=='10' and a[a.index('--actor-threads')+1]=='2'
assert a[a.index('--device')+1]=='cpu' and '--weight-deltas' in a
if entry==new:
 print(json.dumps(dict(existing=True,pid=pid)));sys.exit(0)
assert (b/entry).resolve()==b/'reward-fix/release/game-v0.114.0/tools/remote/remote_actors.py'
s=json.loads((b/'runs/collector/collector.json').read_text())
assert s['connected'] and s['alive']==n
meta=dict(prior_pid=pid,prior_version=s['version'],prior_trajs=s.get('sent',0),rank=rank,actors=n,started_at=time.time(),release=revision)
(w/'collector-switch.json').write_text(json.dumps(meta,indent=2))
"""
 if node in ('gce','aws'):
  code=common+"""
folder=Path('/etc/systemd/system')/(unit+'.d')
src=next(line for line in (folder/'80-forestcraft-rewards.conf').read_text().splitlines() if line.startswith('ExecStart=') and line!='ExecStart=')
assert src.count(entry)==1
override='[Service]\\nEnvironment=STS2_GAME_DIR=/content/sv_rl/ritsu-06161/release/game-v0.114.0/game/v0.114.0\\nExecStart=\\n'+src.replace(entry,new)+'\\n'
tmp=w/'service-override.conf';tmp.write_text(override)
folder=Path('/etc/systemd/system')/(unit+'.d');subprocess.run(['sudo','-n','install','-d',str(folder)],check=True)
subprocess.run(['sudo','-n','install','-m','0644',str(tmp),str(folder/'90-forestcraft-ritsu06161.conf')],check=True)
subprocess.run(['sudo','-n','systemctl','daemon-reload'],check=True)
subprocess.run(['sudo','-n','systemctl','restart',unit],check=True,timeout=110)
newpid=int(subprocess.check_output(['systemctl','show',unit,'-p','MainPID','--value']));assert newpid and newpid!=pid
print(json.dumps(dict(**meta,pid=newpid)))
"""
 else:
  code=common+"""
assert Path('/proc/self/cgroup').read_text().strip()=='0::/'
env=dict(os.fsdecode(x).split('=',1) for x in (proc/'environ').read_bytes().split(bytes(1)) if x and b'=' in x)
env['STS2_GAME_DIR']=str(w/'release/game-v0.114.0/game/v0.114.0')
born=(proc/'stat').read_text().rsplit(')',1)[1].split()[19]
a[a.index(entry)]=new;a[0]=os.readlink(proc/'exe')
stop=w/'finish-previous-collector.py'
stop.write_text("from pathlib import Path\\nimport os,signal,select\\np=Path('/proc/"+str(pid)+"')\\n"
 +"assert p.joinpath('stat').read_text().rsplit(')',1)[1].split()[19]=="+repr(born)+"\\n"
 +"a=p.joinpath('cmdline').read_bytes().split(bytes(1));assert "+repr(os.fsencode(entry))+" in a\\n"
 +"fd=os.pidfd_open("+str(pid)+")\\nsignal.pidfd_send_signal(fd,signal.SIGTERM)\\npoll=select.poll();poll.register(fd,select.POLLIN);poll.poll()\\n")
script=w/'forestcraft-collector.sh'
script.write_text("set -euo pipefail\\ncd /content/sv_rl\\nexec 8>ritsu-06161/collector-upgrade.lock\\nflock -n 8 || exit 1\\n"
 +"echo $$ > ritsu-06161/.next-pid; mv ritsu-06161/.next-pid collector.pid\\npython3 -u "+shlex.quote(str(stop))+"\\n"
 +"exec 9>collector.lock\\nflock 9\\nexec "+shlex.join(a)+"\\n")
log=(b/'collector.log').open('ab')
sp=subprocess.Popen(['bash',str(script)],cwd=b,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=log,start_new_session=True)
print(json.dumps(dict(**meta,pid=sp.pid)))
"""
 print('Switching',node,'after v',watermark,flush=True)
 action=subprocess.run([*cmd(node),shlex.join(['python3','-c',code])],capture_output=True,timeout=125)
 if action.returncode:raise RuntimeError(node+': '+action.stderr.decode(errors='replace')[-400:])
 switched=json.loads(action.stdout);deadline=time.monotonic()+1500
 activated_upper=None
 result={}
 while time.monotonic()<deadline:
  try:
   st=live(node)
   if st['path']==new and activated_upper is None:activated_upper=latest()['version']+1
   if st['path']==new and st['healthy'] and st['engines']==10*n and st['sent']>5:
    row=latest()
    if row['version']>activated_upper+7 and row['remote_bad']==0 and all((t:=row['rank_lag'].get(str(k),[0,0,0]))[0]>t[1] for k in range(rank,rank+n)):
     result=dict(node=node,release=m['bundle'],watermark=watermark,prior_version_upper_bound=activated_upper,switch=switched,worker=st,committed_update=row['version'],steps=row['total_steps'],rank_fresh={str(k):row['rank_lag'][str(k)][0]-row['rank_lag'][str(k)][1] for k in range(rank,rank+n)},accepted=True,observed_at=time.time())
     from audit import check
     _,mapped=check(node,True);write(root/(node+'-modules.json'),mapped)
     write(receipt,result)
     remote(node,"from pathlib import Path\nimport sys,os\np=Path('/content/sv_rl/ritsu-06161/active.json');t=p.with_suffix('.tmp');t.write_bytes(sys.stdin.buffer.read());os.replace(t,p)",json.dumps(result).encode())
     print('Verified',node,row['version'],st['engines'],result['rank_fresh'],flush=True);return result
  except (OSError,ValueError,RuntimeError,subprocess.SubprocessError):pass
  time.sleep(10)
 raise RuntimeError(node+' handoff needs direct inspection before changing another collector')
def live(node):
 n=ranks[node][1]
 code="node="+repr(node)+"; expected="+str(n)+"\n"+r"""
from pathlib import Path
import json,os,subprocess,time
b=Path('/content/sv_rl');p=int(subprocess.check_output(['systemctl','show','forestcraft-'+node+'-collector','-p','MainPID','--value'])) if node in ('gce','aws') else int((b/'collector.pid').read_text())
def args(pid):return [os.fsdecode(x) for x in Path(f'/proc/{pid}/cmdline').read_bytes().split(bytes(1)) if x]
a=args(p);entry=next((x for x in a if x.endswith('/remote_actors.py')),'')
desc={p};queue=[p]
while queue:
 parent=queue.pop()
 for task in Path(f'/proc/{parent}/task').glob('*/children'):
  try:children=[int(x) for x in task.read_text().split()]
  except FileNotFoundError:continue
  for child in children:
   if child not in desc:desc.add(child);queue.append(child)
engines=0
for child in desc:
 try:
  ca=args(child)
  if any(x.endswith('/Sts2Headless.dll') for x in ca):engines+=1
 except FileNotFoundError:continue
st=json.loads((b/'runs/collector/collector.json').read_text());sw=json.loads((b/'ritsu-06161/collector-switch.json').read_text()) if (b/'ritsu-06161/collector-switch.json').is_file() else {}
print(json.dumps(dict(pid=p,path=entry,engines=engines,healthy=bool(st['connected'] and st['alive']==expected and st['started']>=sw.get('started_at',0) and time.time()-st['time']<90 and st.get('weight_delta')),sent=st.get('sent',0),version=st['version'],restarts=st['restarts'],epoch=st.get('archetype_epoch'))))
"""
 return json.loads(remote(node,code,timeout=22))
if __name__=='__main__':
 ap=argparse.ArgumentParser();ap.add_argument('nodes',nargs='+',choices=list(ranks));a=ap.parse_args()
 for node in a.nodes:rollout(node)

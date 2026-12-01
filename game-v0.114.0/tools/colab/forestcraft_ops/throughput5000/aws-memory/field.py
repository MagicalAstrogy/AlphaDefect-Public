"""Admit the repaired CPU donor only on mapped game libraries and fresh, optimized rows."""
import collections
import json
from pathlib import Path
import statistics
import subprocess
import sys
import time
from observe import here,t,c,root,out,remote,observe,save
from aws_roll import receipt,stage,spec
sys.path.insert(0,str(t/'tpu-direct-serving'));import serving
sys.path.insert(0,str(t/'certified-practice'))
import importlib.util
mod=importlib.util.spec_from_file_location('practice_field',t/'certified-practice/field.py');field=importlib.util.module_from_spec(mod);mod.loader.exec_module(field)
def read(p):return json.loads(p.read_bytes())
run=root/'python/runs/forestcraft_colab'
start=read(here/'started.json');cut=read(here/'cut.json');ref=read(t/'puppet-revival/aws-admission.json')
CHECK="""
from pathlib import Path
import os,sys,hashlib,json,time
if sys.prefix!='/content/sv_rl/.venv':os.execv('/content/sv_rl/.venv/bin/python',['/content/sv_rl/.venv/bin/python',*sys.orig_argv[1:]])
import psutil
parent=psutil.Process(pid)
assert Path('/proc/sys/kernel/random/boot_id').read_text().strip()==boot
args=parent.cmdline();assert str(Path(project)/'tools/remote/remote_actors.py') in args
env=parent.environ();exe=Path(env['STS2_DLL']).resolve();rt=(Path(env['STS2_GAME_DIR'])/'mods/STS2-RitsuLib/compat/0.114.0/STS2-RitsuLib.Runtime.dll').resolve()
eng=[p for p in parent.children(recursive=True) if any(x.endswith('Sts2Headless.dll') for x in p.cmdline())]
def has(maps,p):return any(len(x:=l.split(maxsplit=5))==6 and x[5]==str(p) for l in maps.splitlines())
mapped=0;limits=[]
for proc in eng:
 try:
  maps=(Path('/proc')/str(proc.pid)/'maps').read_text();mapped+=int(has(maps,exe) and has(maps,rt))
  limits.append(proc.environ().get('STS2_ACTOR_ENGINE_RECYCLE_MIB'))
 except (OSError,psutil.Error):pass
def digest(p):
 with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
state=json.loads(Path('/content/sv_rl/runs/collector/collector.json').read_text())
print(json.dumps(dict(pid=pid,boot=boot,count=len(eng),maps=mapped,limits=sorted(set(limits)),native=digest(exe),ritsu=digest(rt),config=digest(Path(args[args.index('--config')+1])),
 policy=state['version'],alive=state['alive'],restarts=state['restarts'],at=time.time(),available_mib=psutil.virtual_memory().available>>20)))
"""
def check():
 return json.loads(remote('aws','pid='+repr(start['pid'])+'\nboot='+repr(start['boot'])+'\nproject='+repr(start['role_dir'])+'\n'+CHECK,timeout=18))
def admit():
 for _ in range(100):
  try:
   state=check()
   if state['count']==state['maps']==20 and state['alive']==2 and state['policy']>cut['version']:
    assert state['native']==ref['native'] and state['ritsu']==ref['ritsu'] and state['limits']==['800'] and state['config']==spec['cfg']
    if not (here/'mapped.json').exists():
     primary=serving.check_primary();assert primary['pid']==cut['pid'];receipt('mapped',dict(**state,cut=primary['version']))
    lower=read(here/'mapped.json')['cut'];report=serving.m.native(lower+1,node=serving.o.leader);assert report['pid']==cut['pid']
    found={}
    for r in report['records']:
     if r['skipped'] or not r['epochs'] or r['rows']!=sum(q[0] for q in r['ranks'].values()):continue
     for rank in ('600','601'):
      q=r['ranks'].get(rank)
      if q and q[0]>0 and q[1]>lower:
       found.setdefault(rank,dict(commit=r['version'],used=q[0],oldest=q[1],latest=q[2]))
    if len(found)==2:
     receipt('admission',dict(**state,ranks=found,cut=lower,learner=report['pid'],role_dir=start['role_dir'],new=spec['new']));return
  except (RuntimeError,ValueError,OSError,subprocess.SubprocessError):pass
  time.sleep(7)
 raise RuntimeError('Waiting for mapped native worlds and the two fresh PPO ranks')
def measure(key,pair,logs):
 d=field.segment(*pair);a,b=d['start'],d['end'];records=[]
 path=run/'collectors/aws-singapore/history.jsonl'
 for line in path.open():
  if line.endswith('\n'):
   q=json.loads(line)
   if a<=q['observed_at']<=b and q.get('resources'):records.append(q)
 assert records
 used=sum(d['ranks'].get(k,0) for k in ('600','601'))
 d.update(aws_used=used,aws_sps=used/d['seconds'],points=len(records),
          cpu_mean=statistics.mean(q['resources']['cpu_util'] for q in records),lowest_spare_gb=min(q['resources']['mem_total_gb']-q['resources']['mem_gb'] for q in records),
          stale=sum(logs[v]['rank_lag'].get(k,[0,0,0])[1] for v in range(pair[0],pair[1]+1) for k in ('600','601')),
          arrived=sum(logs[v]['rank_lag'].get(k,[0,0,0])[0] for v in range(pair[0],pair[1]+1) for k in ('600','601')))
 receipt(key,d)
def main():
 if not (here/'admission.json').exists():admit()
 if not (here/'warm-memory.json').exists():observe('warm-memory')
 admit_at=read(here/'admission.json')['at']
 while not read(run/'archetypes_state.json')['mastered']:
  try:
   logs=field.logs_from(cut['version']-350)
   if not (here/'before.json').exists():
    pair=field.bounds(logs,None,600,end=cut['version']);assert pair;measure('before',pair,logs)
   warm=next((v for v in sorted(logs) if logs[v]['time']>=admit_at+120),None)
   if warm:
    first=warm+1
    for i in range(1,4):
     pair=field.bounds(logs,first,600)
     if not pair:break
     key='after-'+str(i)
     if not (here/(key+'.json')).exists():measure(key,pair,logs)
     first=pair[1]+1
    if (here/'after-3.json').exists():
     observe('post-windows');return
  except (OSError,KeyError,TypeError,ValueError,AssertionError):pass
  time.sleep(22)
if __name__=='__main__':main()

"""Re-use the deployed episode-boundary simulator memory control on the existing AWS donor."""
import base64
import hashlib
import json
import os
from pathlib import Path
import sys
import time
from observe import here,t,c,root,out,remote,save
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def receipt(name,rec):save(here/(name+'.json'),rec);save(out/(name+'.json'),rec)
meta=json.loads((here/'initial.json').read_text())
names={'python/sts2env/env.py':'env.py','python/sts2rl/actor.py':'actor.py'}
expected={k:sha(here/'source'/k) for k in names}
fixed={k:sha(here/'candidate'/v) for k,v in names.items()}
spec=dict(source=meta['project'],boot=meta['boot'],initial=meta['pid'],cfg=meta['cfg'],old=expected,new=fixed,
          native=json.loads((t/'macro-cuts/g4-release.json').read_text())['native'],
          unit='forestcraft-aws-collector.service',worlds=20,ranks=[600,601],limit_mib=800,
          entry='tools/remote/remote_actors.py',entry_sha=sha(here/'source/tools/remote/remote_actors.py'))
stage=Path('/content/sv_rl/throughput5000')/('aws-episode-'+fixed['python/sts2rl/actor.py'][:10])
common="""
from pathlib import Path
import fcntl,hashlib,json,os,re,shutil,subprocess,sys,time
def sha(p):
 with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def atom(p,q):
 tmp=p.with_suffix('.incoming');tmp.write_text(json.dumps(q));tmp.replace(p)
def actual():
 pid=int(subprocess.check_output(['systemctl','show',plan['unit'],'-p','MainPID','--value']))
 if not pid:return None,[]
 args=[os.fsdecode(a) for a in (Path('/proc')/str(pid)/'cmdline').read_bytes().split(bytes(1)) if a]
 return pid,args
def sysrun(*args):
 subprocess.run(['sudo','-n',*map(str,args)],stdout=subprocess.PIPE,stderr=subprocess.PIPE,timeout=100,check=True)
src=Path(plan['source']);top=Path(directory);dest=top/'game-v0.114.0';top.mkdir(exist_ok=True,parents=True)
lock=(top/'work.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX)
assert Path('/proc/sys/kernel/random/boot_id').read_text().strip()==plan['boot']
"""
def call(body,timeout=36,data=b'',*,host='aws',plan=None,directory=None):
    actual_plan=spec if plan is None else plan
    actual_dir=stage if directory is None else directory
    return json.loads(remote(host,'plan='+repr(actual_plan)+'\ndirectory='+repr(str(actual_dir))+'\n'+common+body,data,timeout=timeout))
STAGE="""
pid,args=actual();assert pid and str(src/plan['entry']) in args
assert sha(Path(args[args.index('--config')+1]))==plan['cfg']
assert sha(src/plan['entry'])==plan['entry_sha'] and all(sha(src/k)==v for k,v in plan['old'].items())
if not dest.exists():
 candidate=top/'installing'
 if candidate.exists():shutil.rmtree(candidate)
 shutil.copytree(src,candidate,copy_function=os.link,symlinks=True,ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
 for k,encoded in replacements.items():
  import base64
  body=base64.b64decode(encoded);assert hashlib.sha256(body).hexdigest()==plan['new'][k]
  f=candidate/k;assert f.parent.resolve().is_relative_to(candidate)
  tmp=f.with_suffix('.incoming');tmp.write_bytes(body);compile(body,str(f),'exec');tmp.replace(f)
 candidate.rename(dest)
if not (top/'staged.json').is_file():
 unchanged={str(f.relative_to(src)):sha(f) for f in (src/'python').rglob('*') if f.is_file() and '__pycache__' not in f.parts and f.suffix!='.pyc' and str(f.relative_to(src)) not in plan['old']}
 assert all(sha(dest/k)==v for k,v in unchanged.items())
 assert all(sha(src/k)==v for k,v in plan['old'].items()) and all(sha(dest/k)==v for k,v in plan['new'].items())
 assert sha(dest/plan['entry'])==plan['entry_sha']
 env=(Path('/proc')/str(pid)/'environ').read_bytes().split(bytes(1))
 exe=Path(os.fsdecode(next(v.partition(b'=')[2] for v in env if v.startswith(b'STS2_DLL='))))
 assert sha(exe)==plan['native']
 assert (dest/'python/sts2rl/enchant_effects.json').is_file()
 atom(top/'staged.json',dict(boot=plan['boot'],old_pid=pid,old=plan['old'],new=plan['new'],unchanged_data=unchanged,
  native=sha(exe),entry=sha(dest/plan['entry']),role_dir=str(dest),config=plan['cfg'],limit_mib=plan['limit_mib'],at=time.time()))
print((top/'staged.json').read_text())
"""
SWITCH="""
receipt=top/'started.json';prior=json.loads((top/'staged.json').read_text());assert prior['role_dir']==str(dest) and all(sha(dest/k)==v for k,v in plan['new'].items())
pid,args=actual()
if str(dest/plan['entry']) in args:
 assert pid!=plan['initial']
else:
 assert pid and str(src/plan['entry']) in args and args.count(str(src/plan['entry']))==1
 assert sha(Path(args[args.index('--config')+1]))==plan['cfg']
 assert args[args.index('--envs')+1]=='10' and args[args.index('--actors')+1]==str(len(plan['ranks'])) and args[args.index('--rank0')+1]==str(plan['ranks'][0])
 assert args[args.index('--device')+1]=='cpu'
 # The original command line is reused verbatim except for the staged entry and is never logged.
 args[args.index(str(src/plan['entry']))]=str(dest/plan['entry'])
 assert all(re.fullmatch(r'[-A-Za-z0-9_./:=+]+',v) for v in args)
 newline=chr(10)
 native_setting=''
 if plan.get('next_native'):
  overlay=Path(plan['next_dll'])
  assert sha(overlay)==plan['next_native'] and re.fullmatch(r'[-A-Za-z0-9_./]+',str(overlay))
  native_setting='Environment=STS2_DLL='+str(overlay)+newline
 body=('[Service]'+newline+native_setting+'Environment=STS2_ACTOR_ENGINE_RECYCLE_MIB='+str(plan['limit_mib'])+newline+'ExecStart='+newline+'ExecStart='+' '.join(args)+newline).encode()
 drop=Path('/etc/systemd/system')/(plan['unit']+'.d')/plan.get('dropin','zzz-forestcraft-episode-memory.conf')
 assert not drop.exists() or drop.read_bytes()==body
 tmp=top/'memory.conf';tmp.write_bytes(body);sysrun('install','-d',drop.parent);sysrun('install','-m','0644',tmp,drop)
 try:
  sysrun('systemctl','daemon-reload');sysrun('systemctl','restart',plan['unit'])
  pid,args=actual();assert pid and str(dest/plan['entry']) in args
  running_env=(Path('/proc')/str(pid)/'environ').read_bytes().split(bytes(1))
  assert ('STS2_ACTOR_ENGINE_RECYCLE_MIB='+str(plan['limit_mib'])).encode() in running_env
  if native_setting:assert ('STS2_DLL='+plan['next_dll']).encode() in running_env
 except Exception:
  sysrun('rm','--',drop);sysrun('systemctl','daemon-reload');sysrun('systemctl','restart',plan['unit']);raise
env=(Path('/proc')/str(pid)/'environ').read_bytes().split(bytes(1));assert ('STS2_ACTOR_ENGINE_RECYCLE_MIB='+str(plan['limit_mib'])).encode() in env
r=dict(boot=plan['boot'],pid=pid,old=plan['initial'],role_dir=str(dest),config=plan['cfg'],new=plan['new'],limit_mib=plan['limit_mib'],at=time.time())
atom(receipt,r);print(json.dumps(r))
"""
if __name__=='__main__':
    mode=sys.argv[-1]
    if mode=='stage':
        replacements={k:base64.b64encode((here/'candidate'/v).read_bytes()).decode() for k,v in names.items()}
        doc=call('replacements=json.load(sys.stdin)\n'+STAGE,timeout=70,data=json.dumps(replacements).encode());receipt('staged',doc)
        print('Role files verified',len(doc['unchanged_data']),doc['old_pid'],flush=True)
    elif mode=='switch':
        assert (here/'staged.json').is_file() and '1 passed' in (here/'recycle-test.log').read_text()
        sys.path.insert(0,str(t/'tpu-direct-serving'));import serving
        lead=serving.check_primary();assert lead['pid']==1172198 and not lead['mastered'];receipt('cut',lead)
        state=call(SWITCH,timeout=120);receipt('started',state);print({k:state[k] for k in ('pid','old','limit_mib')})

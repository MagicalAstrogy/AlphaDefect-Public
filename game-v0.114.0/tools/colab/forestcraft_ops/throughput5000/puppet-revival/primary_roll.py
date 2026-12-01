"""Resume the same finite Forestcraft run on the corrected native engine at an externally saved commit."""
import fcntl,hashlib,json,os,subprocess,sys,time
from pathlib import Path
from stage_puppets import here,t,c,s,q,read,record,run,root,sha,overlay,g4,m,checks,stage
sys.path.insert(0,str(t/'lycoris-rewards'));import primary
from verify_primary import check_eval,freeze_kit
old=read(s/'g4-started.json');spec=read(here/'g4-release.json')
assert (spec['parent'],spec['previous_config'],spec['config_sha'],spec['next_cap'])==(old['release'],old['config_sha'],old['config_sha'],old['cap'])
def call(body,payload=b'',timeout=70,**params):
 init="""
work=b/'throughput5000/puppet-revival-handoff';work.mkdir(mode=0o700,exist_ok=True)
def value(p):return json.loads(p.read_text())
def atom(p,x):
 tmp=p.with_suffix('.incoming');tmp.write_text(json.dumps(x,indent=2));tmp.replace(p)
"""
 return json.loads(m.remote(m.leader,g4.remote_program(init+body,**params),payload,timeout=timeout))
def prepare():
 gate=s/'primary_guest.py';source=gate.read_text();assert sha(gate)==read(here/'gate-source.json')['source_sha']
 change='plan["next_cap"]>plan["cap"]';assert source.count(change)==1;worker=here/'primary_guest.py'
 worker.write_text(source.replace(change,'plan["next_cap"]==plan["cap"]'));compile(worker.read_text(),str(worker),'exec')
 names={'primary_guest.py':worker.read_bytes(),'resource_guard.py':(t/'lycoris-rewards/resource_guard.py').read_bytes()}
 state=call("""
import io,tarfile,psutil
p=psutil.Process(old['pid']);assert int((b/'forestcraft-job.pid').read_text())==p.pid==os.getpgid(p.pid)==os.getsid(p.pid)
args=p.cmdline();entry=next(v for v in args if v.endswith('/train_defect.py'));src=b/old['stage'];dst=b/spec['runtime_stage']
assert entry==str(src/'release/game-v0.114.0/python/train_defect.py') and sha(b/'recovery/profile.json')==old['profile_sha']
cfg=Path(args[args.index('--config')+1]);next_cfg=dst/'release'/spec['config_member']
assert cfg==b/'memory-update/train-config.json' and sha(cfg)==sha(next_cfg)==spec['config_sha'] and value(next_cfg)==value(cfg)
assert value(cfg)['total_steps']==old['cap'] and value(cfg)['checkpoint_write_ahead']==8
assert value(src/'manifest.json')['bundle']==old['release']==value(dst/'manifest.json')['previous_primary'] and value(dst/'manifest.json')['bundle']==spec['bundle']
assert psutil.virtual_memory().available>8*2**30
with tarfile.open(fileobj=io.BytesIO(sys.stdin.buffer.read())) as tar:
 assert set(tar.getnames())==set(digests)
 for n,expected in digests.items():
  body=tar.extractfile(n).read();assert hashlib.sha256(body).hexdigest()==expected;compile(body,n,'exec');dest=work/n
  if dest.is_file():assert sha(dest)==expected
  else:dest.write_bytes(body)
desc=dict(boot=boot,source_pid=p.pid,source_birth=p.create_time(),entry=entry,previous=old['stage'],previous_sha=old['release'],
 stage=spec['runtime_stage'],bundle=spec['bundle'],native=spec['native'],file_count=spec['files'],worlds=old['worlds'],recycle_mib=old['recycle_mib'],
 source_recycle_mib=old['recycle_mib'],source_profile_sha=old['profile_sha'],cfg_sha=spec['config_sha'],next_cfg_sha=spec['config_sha'],
 config_member=spec['config_member'],cap=old['cap'],next_cap=spec['next_cap'])
f=work/'plan.json'
if f.exists():assert value(f)==desc
else:atom(f,desc)
print(json.dumps(desc))""",overlay(names),old=old,spec={k:spec[k] for k in ('runtime_stage','bundle','native','config_member','config_sha','next_cap','files')},
 digests={k:hashlib.sha256(v).hexdigest() for k,v in names.items()})
 record('g4-plan',state)
def funding(steps):
 from provision import live_rates
 from lesson_field import records
 rows=[(r['time'],r['total_steps']) for r in records(run/'log.jsonl') if r['version']>=old['version'] and r['epochs'] and not r['nan_skipped']]
 end=rows[-1];first=next((v for v in reversed(rows) if v[0]<=end[0]-3600),rows[0])
 assert end[0]>first[0] and end[1]>first[1]
 rate=(end[1]-first[1])/(end[0]-first[0])
 credit=live_rates();assert time.time()-credit['time']<180 and credit['rate']>0
 remaining=spec['next_cap']-steps;cost=remaining/rate/3600*credit['rate'];assert 0<cost<credit['balance']
 return dict(official=credit,seconds=end[0]-first[0],rate=rate,remaining=remaining,estimated_cu=cost,at=time.time())
def activate():
 stage('g4')
 if not (here/'g4-plan.json').exists():prepare()
 if read(run/'archetypes_state.json')['mastered']:return
 state=primary.get('started.json',call)
 if state['error']:raise RuntimeError(str(state['error']))
 if state['result']:start=state['result']
 else:
  evidence=funding(read(run/'status.json')['total_steps']);record('funding',evidence)
  if not primary.get('fenced.json',call)['result']:record('g4-gate-process',primary.gate(call))
  proof=primary.wait_for('fenced.json',1560,call);record('g4-fenced',proof)
  pin=read(here/'g4-fenced-local.json') if (here/'g4-fenced-local.json').exists() else primary.backup(proof,here,spec['runtime_stage'],record)
  assert all(proof[k]==pin[k] for k in ('sha','version','total_steps','course'))
  if time.time()-evidence['official']['time']>180:record('funding-at-checkpoint',funding(proof['total_steps']))
  call("assert value(work/'fenced.json')['sha']==permit['sha'] and not (work/'gate-error.json').exists();atom(work/'permit.json',permit);print(json.dumps(True))",permit=pin)
  start=primary.wait_for('started.json',200,call)
 assert start['release']==spec['bundle'] and start['config_sha']==spec['config_sha'] and start['cap']==old['cap']
 record('g4-started',start);return start
def verify():
 start=read(here/'g4-started.json')
 profile=m.remote(m.leader,g4.remote_program("sys.stdout.buffer.write((b/'recovery/profile.json').read_bytes())"))
 assert hashlib.sha256(profile).hexdigest()==start['profile_sha'] and json.loads(profile)['config_sha256']==spec['config_sha']
 p=c/'recover-primary'/('profile-'+spec['package']+'.json');tmp=p.with_suffix('.incoming');tmp.write_bytes(profile);tmp.replace(p)
 if not (here/'g4-admission.json').is_file():
  for _ in range(85):
   try:
    active=m.native(2**31,node=m.leader)
    if active['pid']==start['pid'] and active['native']:break
   except (OSError,RuntimeError,subprocess.SubprocessError):pass
   time.sleep(3)
  else:raise RuntimeError('The resumed Forestcraft learner did not start')
  record('g4-guard',primary.monitor(start,call));primary.admit(start,spec,lambda d:record('g4-admission',d))
  subprocess.run(['systemctl','--user','restart','forestcraft-colab-monitor.service'],check=True,timeout=50)
 sys.path.insert(0,str(root/'tools/colab'));from sync_forestcraft import sync_once
 forced=False
 while not all((here/(n+'.json')).is_file() for n in ('g4-first-eval','g4-cold-restore')):
  if not (here/'g4-first-eval.json').exists():check_eval(start,record)
  if not (here/'g4-cold-restore.json').exists():
   g=read(run.parent/'.forestcraft_recovery/current/recovery.json')
   if g['runtime_release']==spec['bundle'] and g['version']>=start['version']+5:freeze_kit(start,here,spec['files'],record)
   elif not forced and read(run/'status.json')['version']>=start['version']+8:
    sync_once(m.leader,run,force=True,control_socket=c/(m.leader+'.sock'));subprocess.run([sys.executable,str(c/'freeze-recovery.py')],check=True,timeout=200);forced=True
  time.sleep(14)
 subprocess.run([sys.executable,str(t/'tpu-v6e1/update-accepted-modules.py')],check=True,timeout=140)
def main():
 lock=(here/'primary.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 while not (here/'tpu-admission.json').exists():
  if read(run/'archetypes_state.json')['mastered']:return
  time.sleep(17)
 if not (here/'g4-started.json').is_file() and not activate():return
 verify()
if __name__=='__main__':main()

"""Activate the tested learner at an exact checkpoint and verify every optimizer contributor."""
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from release import here,t,out,run,read,record,sha,save
from stage_io import preflight,g4,m,overlay,previews
from prepare_gate import prepare
sys.path.insert(0,str(t/'lycoris-rewards'))
import primary
from verify_primary import check_eval,freeze_kit
c=t.parent

def call(body,payload=b'',timeout=55,**params):
    setup="""
work=b/'throughput5000/checkpoint-io-handoff';work.mkdir(mode=0o700,exist_ok=True)
def value(p):return json.loads(p.read_text())
def atom(p,doc):
 tmp=p.with_suffix('.pending');tmp.write_text(json.dumps(doc,indent=2));os.replace(tmp,p)
"""
    return json.loads(m.remote(m.leader,g4.remote_program(setup+body,**params),payload,timeout=timeout))

def stage_gate(spec):
    start=read(t/'step-continuation/started.json')
    check=read(here/'g4-checkpoint-probe.json')
    assert check['pid']==start['pid'] and check['stage']==spec['runtime_stage'] and check['state']==[163,124,38,162]
    assert read(here/'g4-preflight.json')['files']==spec['files'] and read(here/'g4-suite.json')['passed']==52
    assert read(here/'public-suite.json')['passed']==56 and read(previews/'tpu-admission.json')['native_sha']==spec['native']
    assert all(read(previews/(role+'-admission.json'))['native']==spec['native'] for role in ['gce','aws'])
    assert prepare()==sha(here/'primary_guest.py')
    files={'primary_guest.py':(here/'primary_guest.py').read_bytes(),'resource_guard.py':(t/'lycoris-rewards/resource_guard.py').read_bytes()}
    old_profile=c/'recover-primary'/('profile-'+Path(start['stage']).name+'.json')
    assert sha(old_profile)==start['profile_sha']==read(t/'step-continuation/g4-cold-restore.json')['profile_sha']
    plan=call("""
import io,psutil,tarfile
with tarfile.open(fileobj=io.BytesIO(sys.stdin.buffer.read())) as tf:
 assert set(tf.getnames())==set(digests)
 for name,h in digests.items():
  content=tf.extractfile(name).read();assert hashlib.sha256(content).hexdigest()==h;compile(content,name,'exec')
  dest=work/name
  if dest.exists():assert sha(dest)==h
  else:dest.write_bytes(content)
p=psutil.Process(source['pid'])
assert int((b/'forestcraft-job.pid').read_text())==p.pid==os.getsid(p.pid)==os.getpgid(p.pid)
args=p.cmdline();entry=next(a for a in args if a.endswith('/train_defect.py'));src=b/source['stage'];dst=b/spec['runtime_stage']
assert entry==str(src/'release/game-v0.114.0/python/train_defect.py') and sha(b/'recovery/profile.json')==source['profile_sha']
cfg=Path(args[args.index('--config')+1]);assert cfg==b/'memory-update/train-config.json' and sha(cfg)==spec['previous_config']
assert sha(dst/'release'/spec['config_member'])==spec['config_sha'] and value(dst/'release'/spec['config_member'])==dict(value(cfg),checkpoint_write_ahead=8)
assert value(dst/'manifest.json')['previous_primary']==value(src/'manifest.json')['bundle']==source['release']
assert value(src/'release'/spec['config_member'])==value(cfg)
assert psutil.virtual_memory().available>8*(2**30) and not value(b/'runs/forestcraft/archetypes_state.json')['mastered']
result=dict(boot=boot,source_pid=p.pid,source_birth=p.create_time(),entry=entry,previous=source['stage'],previous_sha=source['release'],
 stage=spec['runtime_stage'],bundle=spec['bundle'],native=spec['native'],file_count=spec['files'],worlds=source['worlds'],recycle_mib=source['recycle_mib'],
 source_recycle_mib=source['recycle_mib'],source_profile_sha=source['profile_sha'],cfg_sha=spec['previous_config'],next_cfg_sha=spec['config_sha'],
 config_member=spec['config_member'],cap=source['cap'])
f=work/'plan.json'
if f.is_file():assert value(f)==result
else:atom(f,result)
print(json.dumps(result))
""",overlay(files),source=start,spec={k:spec[k] for k in ('runtime_stage','native','files','previous_config','config_member','config_sha','bundle')},
        digests={k:hashlib.sha256(body).hexdigest() for k,body in files.items()},timeout=75)
    record('g4-plan',plan)

def activate():
    spec=read(here/'g4-release.json')
    if not (here/'g4-started.json').is_file():
        preflight()
        if not (here/'g4-plan.json').is_file():stage_gate(spec)
        if read(run/'archetypes_state.json')['mastered']:return
        status=primary.get('started.json',call)
        if status['error']:raise RuntimeError(str(status['error']))
        if not status['result']:
            record('g4-gate-process',primary.gate(call))
            proof=primary.wait_for('fenced.json',1570,call);record('g4-fenced',proof)
            backup_file=here/'g4-fenced-local.json'
            local=read(backup_file) if backup_file.is_file() else primary.backup(proof,here,spec['runtime_stage'],record)
            assert (local['sha'],local['version'],local['total_steps'],local['course'])==(proof['sha'],proof['version'],proof['total_steps'],proof['course'])
            call("""
assert value(work/'fenced.json')['sha']==doc['sha'] and not (work/'gate-error.json').is_file()
atom(work/'permit.json',doc);print(json.dumps(True))""",doc=local)
            start=primary.wait_for('started.json',190,call)
        else:start=status['result']
        assert start['config_sha']==spec['config_sha'] and start['release']==spec['bundle']
        record('g4-started',start)
        save(previews/'g4-started.json',start)
    start=read(here/'g4-started.json')
    profile=m.remote(m.leader,g4.remote_program("sys.stdout.buffer.write((b/'recovery/profile.json').read_bytes())"))
    assert hashlib.sha256(profile).hexdigest()==start['profile_sha'] and json.loads(profile)['config_sha256']==spec['config_sha']
    dest=c/'recover-primary'/('profile-'+Path(start['stage']).name+'.json')
    tmp=dest.with_suffix('.new');tmp.write_bytes(profile);tmp.replace(dest)
    if not (here/'g4-admission.json').is_file():
        for _ in range(80):
            try:
                n=m.native(2**31,node=m.leader)
                if n['pid']==start['pid'] and n['native']:break
            except (OSError,RuntimeError,subprocess.SubprocessError):pass
            time.sleep(3)
        else:raise RuntimeError('New canonical learner did not start')
        record('g4-guard',primary.monitor(start,call))
        primary.admit(start,spec,lambda proof:record('g4-admission',proof))
        subprocess.run(['systemctl','--user','restart','forestcraft-colab-monitor.service'],check=True,timeout=45)

def verify():
    spec=read(here/'g4-release.json');start=read(here/'g4-started.json');admit=read(here/'g4-admission.json')
    assert len(admit['ranks'])==14 and start['pid']==admit['pid'] and admit['loaded']['version']==start['version']
    forced=False
    sys.path.insert(0,str(m.root/'tools/colab'))
    from sync_forestcraft import sync_once
    while not all((here/(n+'.json')).exists() for n in ('g4-first-eval','g4-cold-restore')):
        if not (here/'g4-first-eval.json').exists():check_eval(start,record)
        if not (here/'g4-cold-restore.json').exists():
            gen=read(run.parent/'.forestcraft_recovery/current/recovery.json')
            if gen['runtime_release']==spec['bundle'] and gen['version']>=start['version']+5:
                freeze_kit(start,here,spec['files'],record)
            elif not forced and read(run/'status.json')['version']>=start['version']+8:
                sync_once(m.leader,run,force=True,control_socket=c/(m.leader+'.sock'))
                subprocess.run([sys.executable,str(c/'freeze-recovery.py')],check=True,timeout=190)
                forced=True
        time.sleep(16)

if __name__=='__main__':
    with (here/'owner.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if sys.argv[1]=='activate':activate()
        elif sys.argv[1]=='verify':verify()
        else:raise ValueError('Expected activate or verify')

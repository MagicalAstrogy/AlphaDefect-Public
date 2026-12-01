"""Stage and resume the production policy from its exact complete state with the verified sparse writer."""
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from release_sparse import here,t,c,z,io_lab,read,record,save,sha,root,run
from stage_reward import stage as reward_stage, expected, expected_frames,fixture,g4,m,overlay
sys.path.insert(0,str(t/'lycoris-rewards'));import primary
sys.path.insert(0,str(t/'step-continuation'));import advance
from verify_primary import check_eval,freeze_kit
q=t/'glade-lesson';old=read(io_lab/'g4-started.json');spec=read(here/'g4-release.json')
assert spec['previous_primary']==old['release'] and spec['parent']==read(z/'g4-release.json')['bundle']
def call(body,payload=b'',timeout=65,**params):
    init="""
work=b/'throughput5000/sparse-primary-handoff';work.mkdir(mode=0o700,exist_ok=True)
def value(p):return json.loads(p.read_text())
def atom(p,x):
 tmp=p.with_suffix('.pending');tmp.write_text(json.dumps(x,indent=2));tmp.replace(p)
"""
    return json.loads(m.remote(m.leader,g4.remote_program(init+body,**params),payload,timeout=timeout))

def stage():
    target=Path(spec['directory']);img=target/'extracted'
    suite=read(here/'g4-suite.json');assert suite['bundle']==spec['bundle'] and suite['passed']==54 and suite['public_passed']==58
    bench=read(io_lab/'sparse-physical.json');assert bench['release']==old['release'] and bench['pid']==old['pid'] and bench['counts']==[163,124,38,162]
    assert bench['writer_source']==sha(root/'python/sts2rl/checkpoint_io.py') and bench['allocation_fraction']<1.
    if (here/'g4-preflight.json').is_file():return
    staged=reward_stage('g4');parent=read(z/'g4-release.json')
    assert staged['source_pid']==old['pid'] and staged['native']==parent['native']==spec['native']
    second='game-v0.114.0/python/tests/fixtures/forestcraft_glade_boss_pair.json'
    patch={'native_probe.py':(q/'native_probe.py').read_bytes(),'probe_previews.py':(t/'forest-training-mix/probe_previews.py').read_bytes(),
           'probe_reward.py':(z/'probe_reward.py').read_bytes(),fixture:(img/fixture).read_bytes(),second:(img/second).read_bytes(),
           'manifest.json':(target/'manifest.json').read_bytes(),'file-hashes.json':(target/'file-hashes.json').read_bytes()}
    patch.update({name:(img/name).read_bytes() for name in spec['delta']})
    opts=dict(role='g4',boot=old['boot'],pid=old['pid'],stage=spec['runtime_stage'],source_stage=parent['runtime_stage'],parent=parent['bundle'],
         bundle=spec['bundle'],native=spec['native'],old_native=parent['native'],ritsu=staged['probe']['ritsu'],file_count=spec['files'],changes=spec['delta'],
         preview_expected=expected_frames(),reward_expected=expected(),reward_fixture=fixture,payload={k:hashlib.sha256(v).hexdigest() for k,v in patch.items()})
    proof=json.loads(m.remote(m.leader,g4.remote_program((q/'stage_guest.py').read_text(),plan=opts),overlay(patch),timeout=290))
    assert proof['bundle']==spec['bundle'] and proof['source_pid']==old['pid'] and proof['probe']['calamity']==expected()
    proof['staged_parent']=parent['bundle'];proof['running_predecessor']=old['release'];record('g4-preflight',proof)

def budget():
    from provision import live_rates
    from lesson_field import records
    current=m.native(2**31,node=m.leader);assert current['pid']==old['pid'] and current['native']
    lo=old['version'];recent=[(r['version'],r['time'],r['total_steps'],r['epochs'],r['nan_skipped']) for r in records(run/'log.jsonl') if r['version']>=lo]
    last=recent[-1];first=next(row for row in reversed(recent) if row[1]<=last[1]-3600)
    rows=[r for r in recent if r[0]>first[0]];assert all(r[3]>0 and not r[4] for r in rows)
    funding=live_rates();assert funding['rate']>0 and funding['count']>=1 and time.time()-funding['time']<180
    rate=(last[2]-first[2])/(last[1]-first[1]);steps=spec['next_cap']-last[2];estimate=steps/rate/3600*funding['rate']
    result=dict(official=funding,first=first[:3],last=last[:3],committed_sps=rate,remaining_steps=steps,estimated_cu=estimate,headroom=funding['balance']-estimate,at=time.time())
    record('funding',result)
    if result['headroom']<=0:raise RuntimeError('Combined finite interval exceeds the live funded balance')
    return result

def prepare_gate():
    path=io_lab/'primary_guest.py';source=path.read_text();assert sha(path)=='7ecec3e213b0edaee3f99919939890bb0eaba9c03860cc3a03fa91a7d314ce6e'
    for a,b in [
        ('read(next_cfg)==dict(cfg,checkpoint_write_ahead=8)','read(next_cfg)==dict(cfg,total_steps=plan["next_cap"])'),
        ('and not cfg.get("checkpoint_write_ahead",0)','and cfg["checkpoint_write_ahead"]==8 and plan["next_cap"]>plan["cap"]'),
        ('cap=plan["cap"],write_ahead=8','cap=plan["next_cap"],write_ahead=8')]:
        assert source.count(a)==1;source=source.replace(a,b,1)
    worker=here/'primary_guest.py';worker.write_text(source);compile(source,str(worker),'exec')
    scripts={'primary_guest.py':worker.read_bytes(),'resource_guard.py':(t/'lycoris-rewards/resource_guard.py').read_bytes()}
    doc=call("""
import io,tarfile,psutil
p=psutil.Process(source['pid']);assert int((b/'forestcraft-job.pid').read_text())==p.pid==os.getpgid(p.pid)==os.getsid(p.pid)
args=p.cmdline();entry=next(x for x in args if x.endswith('/train_defect.py'));src=b/source['stage'];dst=b/spec['runtime_stage']
assert entry==str(src/'release/game-v0.114.0/python/train_defect.py') and sha(b/'recovery/profile.json')==source['profile_sha']
cfg=Path(args[args.index('--config')+1]);assert cfg==b/'memory-update/train-config.json' and sha(cfg)==spec['previous_config']
ncfg=dst/'release'/spec['config_member'];assert sha(ncfg)==spec['config_sha'] and value(ncfg)==dict(value(cfg),total_steps=spec['next_cap'])
assert source['cap']==spec['prior_cap']==value(cfg)['total_steps'] and value(cfg)['checkpoint_write_ahead']==8
assert value(src/'manifest.json')['bundle']==source['release']==value(dst/'manifest.json')['previous_primary'] and value(dst/'manifest.json')['bundle']==spec['bundle']
assert psutil.virtual_memory().available>8*(2**30)
with tarfile.open(fileobj=io.BytesIO(sys.stdin.buffer.read())) as tf:
 assert set(tf.getnames())==set(digests)
 for name,digest in digests.items():
  body=tf.extractfile(name).read();assert hashlib.sha256(body).hexdigest()==digest;compile(body,name,'exec');target=work/name
  if target.exists():assert sha(target)==digest
  else:target.write_bytes(body)
desc=dict(boot=boot,source_pid=p.pid,source_birth=p.create_time(),entry=entry,previous=source['stage'],previous_sha=source['release'],
 stage=spec['runtime_stage'],bundle=spec['bundle'],native=spec['native'],file_count=spec['files'],worlds=source['worlds'],recycle_mib=source['recycle_mib'],
 source_recycle_mib=source['recycle_mib'],source_profile_sha=source['profile_sha'],cfg_sha=spec['previous_config'],next_cfg_sha=spec['config_sha'],
 config_member=spec['config_member'],cap=source['cap'],next_cap=spec['next_cap'])
f=work/'plan.json'
if f.exists():assert value(f)==desc
else:atom(f,desc)
print(json.dumps(desc))""",overlay(scripts),source=old,spec={k:spec[k] for k in ('runtime_stage','bundle','config_member','config_sha','previous_config','prior_cap','next_cap','native','files')},
         digests={k:hashlib.sha256(v).hexdigest() for k,v in scripts.items()})
    record('g4-plan',doc)

def activate():
    if not (here/'g4-started.json').is_file():
        stage()
        if not (here/'g4-plan.json').is_file():prepare_gate()
        if read(run/'archetypes_state.json')['mastered']:return
        current=primary.get('started.json',call)
        if current['error']:raise RuntimeError(str(current['error']))
        if current['result']:start=current['result']
        else:
            budget()
            record('g4-gate-process',primary.gate(call))
            proof=primary.wait_for('fenced.json',1560,call);record('g4-fenced',proof)
            local=read(here/'g4-fenced-local.json') if (here/'g4-fenced-local.json').is_file() else primary.backup(proof,here,spec['runtime_stage'],record)
            assert (local['sha'],local['version'],local['total_steps'],local['course'])==(proof['sha'],proof['version'],proof['total_steps'],proof['course'])
            funding=read(here/'funding.json')
            if time.time()-funding['official']['time']>180:
                from provision import live_rates
                rates=live_rates();estimate=(spec['next_cap']-proof['total_steps'])/funding['committed_sps']/3600*rates['rate']
                record('funding-at-checkpoint',dict(official=rates,remaining=spec['next_cap']-proof['total_steps'],estimated_cu=estimate,at=time.time()))
                if rates['rate']<=0 or rates['balance']<=estimate:raise RuntimeError('Combined finite interval is no longer within the funded balance')
            call("assert value(work/'fenced.json')['sha']==doc['sha'] and not (work/'gate-error.json').exists();atom(work/'permit.json',doc);print(json.dumps(True))",doc=local)
            start=primary.wait_for('started.json',180,call)
        assert start['release']==spec['bundle'] and start['config_sha']==spec['config_sha'] and start['cap']==spec['next_cap']
        record('g4-started',start)
    start=read(here/'g4-started.json');profile=m.remote(m.leader,g4.remote_program("sys.stdout.buffer.write((b/'recovery/profile.json').read_bytes())"))
    assert hashlib.sha256(profile).hexdigest()==start['profile_sha'] and json.loads(profile)['config_sha256']==spec['config_sha']
    dest=c/'recover-primary'/('profile-'+spec['package']+'.json');tmp=dest.with_suffix('.incoming');tmp.write_bytes(profile);tmp.replace(dest)
    if not (here/'g4-admission.json').is_file():
        for _ in range(75):
            try:
                active=m.native(2**31,node=m.leader)
                if active['pid']==start['pid'] and active['native']:break
            except (OSError,RuntimeError,subprocess.SubprocessError):pass
            time.sleep(3)
        else:raise RuntimeError('Sparse learner did not start')
        record('g4-guard',primary.monitor(start,call));primary.admit(start,spec,lambda q:record('g4-admission',q))
        subprocess.run(['systemctl','--user','restart','forestcraft-colab-monitor.service'],check=True,timeout=60)
    if not (here/'monitor-handoff.json').is_file():
        old_unit='forestcraft-checkpoint-field.service'
        if subprocess.run(['systemctl','--user','is-active','--quiet',old_unit]).returncode==0:
            subprocess.run(['systemctl','--user','stop',old_unit],check=True,timeout=40)
        continued='forestcraft-preview-collectors.service'
        if subprocess.run(['systemctl','--user','is-active','--quiet',continued]).returncode==0:
            subprocess.run(['systemctl','--user','restart',continued],check=True,timeout=40)
        record('monitor-handoff',dict(old=old['pid'],current=start['pid'],field='forestcraft-sparse-field',at=time.time()))
    return start

def verify(start):
    sys.path.insert(0,str(root/'tools/colab'));from sync_forestcraft import sync_once
    forced=False
    while not all((here/(n+'.json')).is_file() for n in ('g4-first-eval','g4-cold-restore')):
        if not (here/'g4-first-eval.json').exists():check_eval(start,record)
        if not (here/'g4-cold-restore.json').exists():
            g=read(run.parent/'.forestcraft_recovery/current/recovery.json')
            if g['runtime_release']==spec['bundle'] and g['version']>=start['version']+5:freeze_kit(start,here,spec['files'],record)
            elif not forced and read(run/'status.json')['version']>=start['version']+8:
                sync_once(m.leader,run,force=True,control_socket=c/(m.leader+'.sock'))
                subprocess.run([sys.executable,str(c/'freeze-recovery.py')],check=True,timeout=200);forced=True
        time.sleep(15)
    subprocess.run([sys.executable,str(t/'tpu-v6e1/update-accepted-modules.py')],check=True,timeout=130)
def main():
    guard=(here/'owner.lock').open('a');fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
    while not (io_lab/'sparse-physical.json').is_file() or not (here/'g4-suite.json').is_file():
        if read(run/'archetypes_state.json')['mastered']:return
        time.sleep(17)
    if sys.argv[1]=='stage':stage();return
    while not (z/'tpu-admission.json').exists():
        if read(run/'archetypes_state.json')['mastered']:return
        time.sleep(20)
    result=activate()
    if result:verify(result)
if __name__=='__main__':main()

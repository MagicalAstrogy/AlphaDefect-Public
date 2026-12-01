"""Continue at the current learner's natural limit after checking the saved state and live balance."""
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from release_roles import here,t,c,old_watch,read,record,run,sha,save
from stage_reward import stage,g4,m
sys.path.insert(0,str(t/'step-continuation'));import advance
sys.path.insert(0,str(t/'lycoris-rewards'));import primary
from verify_primary import check_eval,freeze_kit
spec=read(here/'g4-release.json');start_from=read(old_watch/'g4-started.json')
assert spec['parent']==start_from['release'] and spec['prior_cap']==start_from['cap']
plan=dict(prior_cap=spec['prior_cap'],next_cap=spec['next_cap'],previous_config=spec['previous_config'],config_sha=spec['config_sha'],
          config_path=spec['config_member'],native=spec['native'],release=spec['bundle'],total_files=spec['files'])

def call(body,data=b'',timeout=60,**opts):
    setup="""
src=b/source_stage;dst=b/target_stage;control=b/'throughput5000/calamity-600m';control.mkdir(mode=0o700,exist_ok=True);work=control
def read(p):return json.loads(p.read_text())
def put(p,doc):
 tmp=p.with_suffix('.pending');tmp.write_text(json.dumps(doc,indent=2));tmp.replace(p)
value=read;atom=put
"""
    return json.loads(m.remote(m.leader,g4.remote_program(setup+body,source_stage=start_from['stage'],target_stage=spec['runtime_stage'],**opts),data,timeout=timeout))

def prepare():
    pre=stage('g4');assert pre['bundle']==spec['bundle'] and pre['files']==spec['files']
    guard=(t/'lycoris-rewards/resource_guard.py').read_bytes()
    physical=call("""
assert int((b/'forestcraft-job.pid').read_text())==pid
cfg=b/'memory-update/train-config.json';next_cfg=dst/'release'/member
assert sha(cfg)==prior_cfg and sha(next_cfg)==new_cfg and read(next_cfg)==dict(read(cfg),total_steps=cap)
assert read(src/'manifest.json')['bundle']==previous and read(dst/'manifest.json')['previous_primary']==previous
assert read(dst/'manifest.json')['bundle']==bundle and sha(dst/'release'/dll)==native
entry=control/'resource_guard.py';raw=sys.stdin.buffer.read();assert hashlib.sha256(raw).hexdigest()==digest
if entry.exists():assert sha(entry)==digest
else:entry.write_bytes(raw)
stamp=dict(boot=boot,source_pid=pid,source=previous,release=bundle,native=native,stage=target_stage,files=files,cfg_sha=new_cfg,at=time.time())
put(dst/'staged.json',stamp);print(json.dumps(stamp))""",guard,pid=start_from['pid'],member=spec['config_member'],cap=spec['next_cap'],previous=start_from['release'],
             bundle=spec['bundle'],native=spec['native'],dll='game-v0.114.0/engine/Sts2Headless/bin/Release/net9.0/Sts2Headless.dll',new_cfg=spec['config_sha'],
             prior_cfg=spec['previous_config'],files=spec['files'],digest=hashlib.sha256(guard).hexdigest())
    record('g4-staging',physical)

def horizon_speed():
    # Use actual recent wall time, including any interruptions, before budgeting this finite interval.
    path=run/'log.jsonl';latest=read(run/'status.json')['version']
    rows=[]
    with path.open('rb') as stream:
        for l in stream:
            if l.endswith(b'\n'):
                q=json.loads(l)
                if latest-4500<=q['version']<=latest:rows.append((q['time'],q['total_steps'],q['version']))
    tail=rows[-1];initial=next(q for q in reversed(rows) if tail[0]-q[0]>=3600)
    sps=(tail[1]-initial[1])/(tail[0]-initial[0])
    record('funding-basis',dict(versions=[initial[2],tail[2]],seconds=tail[0]-initial[0],committed=tail[1]-initial[1],sps=sps))
    return sps

def main():
    lock=(here/'natural-limit.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    while not (here/'g4-started.json').is_file():
        course=read(run/'archetypes_state.json')
        try:state=read(run/'status.json')
        except (FileNotFoundError,ValueError):
            time.sleep(4);continue
        if course['mastered']:return
        if state['pid']!=start_from['pid']:
            saved=call("f=control/'started.json';print(json.dumps(read(f) if f.is_file() else None))")
            if saved and saved['pid']==state['pid'] and saved['release']==spec['bundle']:
                record('g4-started',saved);break
            # A later validated revision may have superseded the pre-staged interval.
            # Never apply an old launch profile to another active owner.
            record('source-superseded',dict(expected=start_from['pid'],actual=state['pid'],at=time.time()));return
        if state['total_steps']<plan['prior_cap']-1_000_000:time.sleep(55);continue
        if not (here/'g4-staging.json').exists():prepare()
        checking=advance.resolved_checkpoint(start_from,plan,call)
        if checking['state']=='mastered':return
        if checking['state']=='started':record('g4-started',checking['record']);break
        if checking['state']=='stopped-before-limit':raise RuntimeError('Learner stopped before its finite limit')
        if checking['state']!='checkpoint':time.sleep(7);continue
        proof=checking['record'];record('natural-limit',proof)
        archive=read(here/'backup.json') if (here/'backup.json').is_file() else advance.backup(proof,here,record)
        assert archive['checkpoint_sha256']==proof['sha'] and archive['version']==proof['version'] and proof['source']==start_from['release']
        advance.funds(proof,plan,record,horizon_speed())
        result=advance.launch(proof,plan,archive,call)
        if result.get('wait_sampler'):time.sleep(3);continue
        record('g4-started',result)
    start=read(here/'g4-started.json');profile=m.remote(m.leader,g4.remote_program("sys.stdout.buffer.write((b/'recovery/profile.json').read_bytes())"))
    assert hashlib.sha256(profile).hexdigest()==start['profile_sha'] and json.loads(profile)['config_sha256']==spec['config_sha']
    dest=c/'recover-primary'/('profile-'+Path(start['stage']).name+'.json');tmp=dest.with_suffix('.incoming');tmp.write_bytes(profile);tmp.replace(dest)
    if not (here/'g4-admission.json').exists():
        for _ in range(80):
            try:
                state=m.native(2**31,node=m.leader)
                if state['pid']==start['pid'] and state['native']:break
            except (OSError,RuntimeError,subprocess.SubprocessError):pass
            time.sleep(3)
        else:raise RuntimeError('The continued learner did not start')
        record('g4-guard',primary.monitor(start,call));primary.admit(start,spec,lambda q:record('g4-admission',q))
        subprocess.run(['systemctl','--user','restart','forestcraft-colab-monitor.service'],check=True,timeout=60)
    sys.path.insert(0,str(m.root/'tools/colab'));from sync_forestcraft import sync_once
    forced=False
    while not all((here/(n+'.json')).is_file() for n in ('g4-first-eval','g4-cold-restore')):
        if not (here/'g4-first-eval.json').is_file():check_eval(start,record)
        if not (here/'g4-cold-restore.json').is_file():
            gen=read(run.parent/'.forestcraft_recovery/current/recovery.json')
            if gen['runtime_release']==spec['bundle'] and gen['version']>=start['version']+5:
                freeze_kit(start,here,spec['files'],record)
            elif not forced and read(run/'status.json')['version']>=start['version']+8:
                sync_once(m.leader,run,force=True,control_socket=c/(m.leader+'.sock'))
                subprocess.run([sys.executable,str(c/'freeze-recovery.py')],check=True,timeout=220);forced=True
        time.sleep(18)
    subprocess.run([sys.executable,str(t/'tpu-v6e1/update-accepted-modules.py')],check=True,timeout=120)
if __name__=='__main__':main()

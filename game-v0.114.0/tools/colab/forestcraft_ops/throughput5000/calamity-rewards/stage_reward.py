"""Stage and admit the tested reward correction on the pre-existing campaign machines."""
import hashlib
import json
import sys
import time
from pathlib import Path
from release_roles import here,t,c,case,read,record,original,build,old_watch,w,root,run,sha
sys.path.insert(0,str(t/'forest-training-mix'))
from role_stage import cpu_role,m,g4,overlay
from roll_common import credit
import cpu_roll,tpu_roll

q=t/'glade-lesson';u=t/'tpu-v6e1';fixture='game-v0.114.0/python/tests/fixtures/forestcraft_calamity_rewards.json'
def expected_frames():
    evidence=read(here/'conditional-preview-parity.json')
    return evidence['candidate']

def checks():
    proof=read(case/'verified.json');p=read(here/'public-suite.json')
    assert p['native']==proof['candidate'] and p['passed']==57 and proof['controls']==27
    for role in ('g4','tpu'):
        staged=read(here/(role+'-release.json'));tests=read(here/(role+'-suite.json'))
        assert p[role]==tests['bundle']==staged['bundle'] and tests['native']==staged['native']==proof['candidate']
        assert staged['parent']==original(role)['bundle']
    return read(here/'g4-release.json')
def expected():
    match=read(case/'matched.json');path=match['candidate']['trail']
    return dict(seed=match['seed'],actions=172,native=match['candidate']['dll'],first='REWARDS',follow=[r['decision'] for r in path],
                final_floor=path[-1]['floor'],final_hp=path[-1]['hp'],combat_wins_delta=1)
def stage(role):
    leader=checks();file=here/(role+'-preflight.json')
    if file.exists():
        v=read(file);assert v['probe']['calamity']==expected() and v['native']==leader['native'];return v
    assert not read(run/'archetypes_state.json')['mastered']
    glade='game-v0.114.0/python/tests/fixtures/forestcraft_glade_boss_pair.json'
    payload={'native_probe.py':(q/'native_probe.py').read_bytes(),'probe_previews.py':(t/'forest-training-mix/probe_previews.py').read_bytes(),
             'probe_reward.py':(here/'probe_reward.py').read_bytes(),fixture:(root/fixture.split('/',1)[1]).read_bytes(),glade:(root/glade.split('/',1)[1]).read_bytes()}
    plan=dict(role=role,native=leader['native'],old_native=leader['source_native'],ritsu=read(w/(role+'-preflight.json'))['probe']['ritsu'],
              preview_expected=expected_frames(),reward_fixture=fixture,reward_expected=expected(),work_prefix='native-calamity-')
    if role in ('g4','tpu'):
        spec=read(here/(role+'-release.json'));previous=original(role);folder=Path(spec['directory']);img=folder/'extracted' if role=='g4' else folder/'verified'/spec['bundle'][:12]
        payload.update({k:(img/k).read_bytes() for k in spec['changed']})
        payload['manifest.json']=(folder/('manifest.json' if role=='g4' else 'release.json')).read_bytes();payload['file-hashes.json']=(folder/'file-hashes.json').read_bytes()
        plan.update(stage=spec['runtime_stage'],source_stage=previous['runtime_stage'],parent=spec['parent'],bundle=spec['bundle'],changes=spec['changed'],file_count=spec['files'])
        if role=='g4':
            start=read(old_watch/'g4-started.json');plan.update(boot=start['boot'],pid=start['pid'])
        else:
            assert (t/'tpu-direct-serving/maintenance').is_file();plan['boot']=read(u/'host.json')['boot']
    else:
        plan.update(cpu_role(role));changed={}
        for name in ('Sts2Headless.dll','Sts2Headless.pdb'):
            f=case/'published'/name;payload[name]=f.read_bytes();changed[name]=sha(f)
        plan['changes']=changed
    plan['payload']={k:hashlib.sha256(v).hexdigest() for k,v in payload.items()}
    script=(q/'stage_guest.py').read_text()
    if role=='g4':node,body=m.leader,g4.remote_program(script,plan=plan)
    elif role=='tpu':node,body=m.name,m.code(script,plan=plan)
    else:node,body=role,'plan='+repr(plan)+'\n'+script
    result=json.loads(m.remote(node,body,overlay(payload),timeout=240))
    assert result['boot']==plan['boot'] and result['probe']['calamity']==expected() and result['probe']['previews']==expected_frames()
    record(role+'-preflight',result);return result

def provider(role,body,*args,**kwargs):
    proof=read(here/(role+'-preflight.json'));inc=cpu_role(role);assert inc['boot']==proof['boot']
    inc.update(env={'STS2_DLL':str(Path(proof['previous_directory'])/'Sts2Headless.dll')},sha=proof['previous'])
    return credit(role,body,*args,context=dict(inc=inc,newsha=proof['native'],work_prefix='native-calamity-'),**kwargs)

def collectors():
    import subprocess
    # Avoid a source change in the pre-registered throughput comparison of the current G4 writer.
    while not (old_watch/'inode-trial-result.json').is_file():
        if read(run/'archetypes_state.json')['mastered']:return
        time.sleep(35)
    for role in ('g4','aws','gce','tpu'):
        if read(run/'archetypes_state.json')['mastered']:return
        if role=='tpu':
            tpu_roll.manage(here,read(here/'tpu-release.json'),lambda:stage(role),record)
        else:
            stage(role)
            if role in ('aws','gce'):cpu_roll.main(role,receipts=here,resolve=checks,transport=provider,write=record,dropin='zz-forestcraft-rewards.conf')
    subprocess.run([sys.executable,str(u/'update-accepted-modules.py')],check=True,timeout=120)
if __name__=='__main__':
    if sys.argv[1]=='collectors':collectors()
    else:stage(sys.argv[1])

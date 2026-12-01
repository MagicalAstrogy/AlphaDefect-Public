"""Stage the verified release and roll the existing CPU and TPU workers without changing their training slots."""
import fcntl
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time
from package_arrow import here,t,u,case,root,run,read,save,sha,record,source,tree
sys.path.insert(0,str(t/'puppet-revival'))
import stage_puppets as prev
from role_stage import cpu_role
import gce_memory
arrow_key='game-v0.114.0/python/tests/fixtures/forestcraft_arrow_boss_pair.json'
def checks():
    local=read(case/'verified.json');expect=read(here/'expected.json');assert local['passed']==78 and local['renewed']==42
    assert expect['native']==local['candidate'] and expect['entry_hp']==33 and not expect['second_won']
    for role,n in [('g4',61),('tpu',55)]:
        spec=read(here/(role+'-release.json'));proof=read(here/(role+'-suite.json'))
        assert proof['native']==spec['native']==local['candidate'] and proof['bundle']==spec['bundle'] and proof['passed']==n
        assert spec['parent']==source(role)['bundle']
    return read(here/'g4-release.json')
def stage(role):
    common=checks();result=here/(role+'-preflight.json');baseline=read(t/'puppet-revival'/(role+'-preflight.json'))
    expected=dict(baseline['probe']);expected_arrow=read(here/'expected.json')
    for key in ('previews','calamity','puppets'):
        assert expected[key]['native']==common['source_native']
        expected[key]=dict(expected[key],native=common['native'])
    if result.is_file():
        q=read(result);assert q['native']==common['native'] and q['probe']['arrow']==expected_arrow;return q
    payload={'native_probe.py':(t/'glade-lesson/native_probe.py').read_bytes(),'probe_previews.py':(t/'forest-training-mix/probe_previews.py').read_bytes(),
             'probe_reward.py':(t/'calamity-rewards/probe_reward.py').read_bytes(),'probe_puppets.py':(t/'puppet-revival/probe.py').read_bytes(),
             'puppet-cases.json':(t/'puppet-revival/cases.json').read_bytes(),'probe_arrow.py':(here/'probe_arrow.py').read_bytes()}
    for name in (prev.CALAMITY,prev.GLADE,arrow_key):payload[name]=(root/name.split('/',1)[1]).read_bytes()
    plan=dict(role=role,native=common['native'],old_native=common['source_native'],ritsu=expected['ritsu'],preview_expected=expected['previews'],
              reward_fixture=prev.CALAMITY,reward_expected=expected['calamity'],puppet_cases=expected['puppets'],arrow_fixture=arrow_key,arrow_expected=expected_arrow,work_prefix='native-arrow-')
    if role in ('g4','tpu'):
        spec=read(here/(role+'-release.json'));folder=Path(spec['directory']);img=tree(role,spec)
        payload.update({n:(img/n).read_bytes() for n in spec['changed']})
        payload['manifest.json']=(folder/('manifest.json' if role=='g4' else 'release.json')).read_bytes()
        payload['file-hashes.json']=(folder/'file-hashes.json').read_bytes()
        old=source(role)
        plan.update(stage=spec['runtime_stage'],source_stage=old['runtime_stage'],parent=old['bundle'],bundle=spec['bundle'],changes=spec['changed'],file_count=spec['files'])
        if role=='g4':
            owner=read(t/'macro-cuts/g4-started.json');assert owner['release']==old['bundle']
            plan.update(boot=owner['boot'],pid=owner['pid'])
        else:
            assert (t/'tpu-direct-serving/maintenance').is_file()
            plan['boot']=read(u/'host.json')['boot']
    else:
        plan.update(cpu_role(role));files={k:(case/'candidate'/k).read_bytes() for k in ('Sts2Headless.dll','Sts2Headless.pdb')}
        payload.update(files);plan['changes']={k:hashlib.sha256(v).hexdigest() for k,v in files.items()}
    plan['payload']={k:hashlib.sha256(v).hexdigest() for k,v in payload.items()}
    code=(here/'stage_guest.py').read_text()
    if role=='g4':node,body=prev.m.leader,prev.g4.remote_program(code,plan=plan)
    elif role=='tpu':node,body=prev.m.name,prev.m.code(code,plan=plan)
    else:node,body=role,'plan='+repr(plan)+'\n'+code
    q=json.loads(prev.m.remote(node,body,prev.overlay(payload),timeout=420))
    assert q['native']==common['native'] and q['boot']==plan['boot'] and q['probe']['arrow']==expected_arrow
    assert all(q['probe'][k]==expected[k] for k in ('previews','calamity','puppets','ritsu','second_boss','second_hp'))
    record(role+'-preflight',q);return q
def transport(role,body,*args,**kwargs):
    pre=read(here/(role+'-preflight.json'));inc=cpu_role(role);assert pre['boot']==inc['boot']
    if role=='gce' and (here/'gce-process.json').is_file():
        inc['role_dir']=read(here/'gce-process.json')['sampler_directory']
    inc.update(env={'STS2_DLL':str(Path(pre['previous_directory'])/'Sts2Headless.dll')},sha=pre['previous'])
    return prev.credit(role,body,*args,context=dict(inc=inc,newsha=pre['native'],work_prefix='native-arrow-'),**kwargs)
def course_done():return read(run/'archetypes_state.json')['mastered']
def main():
    with (here/'roll.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        while not all((here/(v+'.json')).exists() for v in ('g4-suite','tpu-suite','expected')) or not (t/'aws-memory/after-3.json').exists():
            if course_done():return
            time.sleep(16)
        for role in ('g4','gce','aws','tpu'):
            if course_done():return
            if role=='tpu':
                prev.tpu_roll.manage(here,read(here/'tpu-release.json'),lambda:stage(role),record)
                continue
            if role=='aws':
                # The short arithmetic benchmark uses a frozen copy from the current donor.
                # Let that one bounded diagnostic exit before measuring the native switch.
                while not (t/'aws-inference/result.json').exists():
                    if course_done():return
                    started=t/'aws-inference/started.json'
                    if started.exists() and time.time()-read(started)['at']>450:break
                    if not started.exists() and time.time()-read(t/'aws-memory/after-3.json')['end']>480:break
                    time.sleep(12)
            stage(role)
            if role in ('gce','aws'):
                if role=='gce' and not (here/'gce-process.json').exists():gce_memory.switch()
                prev.cpu_roll.main(role,receipts=here,resolve=checks,transport=transport,write=record,dropin='zzzzzz-forestcraft-arrow-native.conf')
if __name__=='__main__':main()

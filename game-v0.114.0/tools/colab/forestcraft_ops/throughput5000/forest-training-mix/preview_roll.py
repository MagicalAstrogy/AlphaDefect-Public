"""Stage a verified Forestcraft R2R with the paired native probes on the assigned role."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

here=Path(__file__).resolve().parent
q=here.parent/'glade-lesson';sys.path.insert(0,str(q))
from preview_release import build, work, record, root, run, read, sha
from role_stage import cpu_role, m, g4, overlay, c, u
from roll_common import credit
import cpu_roll
import tpu_roll


def checks():
    fixed=read(work/'verified.json')
    for role in ('g4','tpu'):
        release=build(role);suite=read(work/(role+'-suite.json'))
        assert release['native']==suite['native']==fixed['candidate'] and release['bundle']==suite['bundle']
    result=read(run/'performance_5000/learning-diagnostics/conditional-preview-games/result.json')
    for name,digest in [('reference',fixed['incumbent']),('corrected',fixed['candidate'])]:
        assert result[name]['native']==digest and result[name]['games']==80
    return dict(native=fixed['candidate'],source_native=fixed['incumbent'])


def expected_frames():
    actual=read(run/'performance_5000/learning-diagnostics/conditional-previews-corrected-v30.json')
    frames=[(r['frame'],r['next_frame']) for case in ('amulet','wisp','springbloom','oberon') for r in actual['cases'][case]]
    return dict(native=actual['native'],actions=len(frames),trajectory_sha=hashlib.sha256(json.dumps(frames).encode()).hexdigest())


def stage(role):
    common=checks();done=work/(role+'-preflight.json')
    if done.is_file():
        evidence=read(done);assert evidence['native']==common['native'] and evidence['probe']['previews']==expected_frames();return evidence
    assert not read(run/'archetypes_state.json')['mastered']
    key='game-v0.114.0/python/tests/fixtures/forestcraft_glade_boss_pair.json'
    payload={'native_probe.py':(q/'native_probe.py').read_bytes(),'probe_previews.py':(here/'probe_previews.py').read_bytes(),
             key:(root/key.split('/',1)[1]).read_bytes()}
    params=dict(role=role,native=common['native'],old_native=common['source_native'],ritsu=read(c/'gce-west4/release.json')['ritsu'],
                preview_expected=expected_frames(),work_prefix='native-preview-')
    if role in ('g4','tpu'):
        release=build(role);directory=Path(release['directory'])
        image=directory/'extracted' if role=='g4' else directory/'verified'/release['bundle'][:12]
        for k in release['changed']:payload[k]=(image/k).read_bytes()
        payload['file-hashes.json']=(directory/'file-hashes.json').read_bytes()
        payload['manifest.json']=(directory/('manifest.json' if role=='g4' else 'release.json')).read_bytes()
        previous=read(q/'g4-release.json' if role=='g4' else here.parent/'simulator-pipes/release.json')
        assert previous['bundle']==release['parent']
        params.update(parent=release['parent'],stage=release['runtime_stage'],bundle=release['bundle'],changes=release['changed'],
                      file_count=release['files'],source_stage=previous['runtime_stage'])
        if role=='g4':
            start=read(here.parent/'step-continuation/started.json');params.update(boot=start['boot'],pid=start['pid'])
        else:
            assert (here.parent/'tpu-direct-serving/maintenance').is_file()
            params['boot']=read(u/'host.json')['boot']
    else:
        params.update(cpu_role(role)); changes={}
        for k in ('Sts2Headless.dll','Sts2Headless.pdb'):
            f=work/'published'/k;payload[k]=f.read_bytes();changes[k]=sha(f)
        params['changes']=changes
    params['payload']={k:hashlib.sha256(body).hexdigest() for k,body in payload.items()}
    body=(q/'stage_guest.py').read_text()
    if role=='g4':code,node=g4.remote_program(body,plan=params),m.leader
    elif role=='tpu':code,node=m.code(body,plan=params),m.name
    else:code,node='plan='+repr(params)+'\n'+body,role
    evidence=json.loads(m.remote(node,code,overlay(payload),timeout=210))
    assert evidence['native']==common['native'] and evidence['boot']==params['boot'] and evidence['probe']['previews']==expected_frames()
    record(role+'-preflight',evidence);return evidence


def transport(role,body,*args,**kwargs):
    tested=read(work/(role+'-preflight.json'));inc=cpu_role(role)
    assert inc['boot']==tested['boot'];inc['env']={'STS2_DLL':str(Path(tested['previous_directory'])/'Sts2Headless.dll')};inc['sha']=tested['previous']
    return credit(role,body,*args,context=dict(inc=inc,newsha=tested['native'],work_prefix='native-preview-'),**kwargs)


def admit(role):
    if role=='tpu':tpu_roll.manage(work,build('tpu'),lambda:stage('tpu'),record)
    elif role in ('aws','gce'):
        stage(role)
        cpu_roll.main(role,receipts=work,resolve=checks,transport=transport,write=record,dropin='zz-forestcraft-preview.conf')
    else:raise ValueError('The canonical learner uses its checkpoint handoff.')


def campaign():
    import subprocess
    from preview_field import prior,subsequent
    while not all((work/(r+'-suite.json')).is_file() for r in ('g4','tpu')):
        if read(run/'archetypes_state.json')['mastered']:return
        time.sleep(13)
    checks()
    selection=read(work/'decision.json')
    measured=read(run/'performance_5000/learning-diagnostics/conditional-preview-games/result.json')
    assert selection['exam_sha']==sha(run/'performance_5000/learning-diagnostics/conditional-preview-games/result.json')
    assert selection['staged_native']==measured['corrected']['native'] and selection['active_learners']==1
    if read(run/'archetypes_state.json')['mastered']:return
    stage('g4')
    prior()
    for role in ('aws','gce','tpu'):
        if read(run/'archetypes_state.json')['mastered']:return
        admit(role)
    subprocess.run([sys.executable,str(u/'update-accepted-modules.py')],check=True,timeout=100)
    subsequent()


def main():
    ap=argparse.ArgumentParser();ap.add_argument('op',choices=['stage','admit','campaign']);ap.add_argument('role',nargs='?',choices=['aws','gce','tpu','g4']);a=ap.parse_args()
    if a.op=='campaign':campaign()
    elif a.op=='stage':stage(a.role)
    else:admit(a.role)


if __name__=='__main__':main()

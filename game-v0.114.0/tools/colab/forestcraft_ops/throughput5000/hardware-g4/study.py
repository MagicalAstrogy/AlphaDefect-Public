"""Measure one additional Colab GPU shape with the already frozen collector inputs."""
import argparse
import hashlib
import importlib.util
import json
import os
import shlex
import subprocess
import sys
import time
from pathlib import Path

source=Path(__file__).resolve().parent
w=source.parent;h=w/'hardware';c=w.parent
variant=os.environ.get('FORESTCRAFT_TRIAL_GPU','G4')
if variant not in ('L4','H100','G4','T4'):raise ValueError('Unknown collector trial')
d=w/('hardware-'+variant.lower());d.mkdir(exist_ok=True)
if d!=source:
    for filename in ('calibrate-collector.py','candidate-job.py'):
        if not (d/filename).exists():(d/filename).symlink_to(source/filename)
sys.path[:0]=[str(h),str(c/'ritsu-06161')]
from provider import request,inventory
from operate import invoke
from stage import root,save,remote,ssh
from compare import load as metric
name='sv-elf-gpu2'
unit='forestcraft-colab-tunnels-gpu2'
mon='forestcraft-colab-monitor-gpu2'
runs=root/'python/runs/forestcraft_colab';perf=runs/'performance_5000';out=perf/('collector-'+variant.lower())
out.mkdir(exist_ok=True)
def module(filename):
    p=h/filename
    spec=importlib.util.spec_from_file_location(p.stem.replace('-','_'),p)
    m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
    return m
def read(path):return json.loads(path.read_text())
def sha(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def gate():
    assert read(perf/'hardware/retention-decision.json')['decision']=='retain'
    assert read(perf/'trainer-hardware/released.json')['session']=='sv-elf-trainer-test'
    assert read(perf/'trainer-hardware/decision.json')['observed_production_incoming_rows_per_second']<5000
    current=read(perf/'native-profile/live-comparison.json')['candidate']
    assert current['cluster_sps']<5000 and current['wait_share']>0
    assert not read(runs/'archetypes_state.json')['mastered']
    return current
def allocate():
    current=gate()
    if (out/'candidate-release.json').exists():raise RuntimeError('This measured trial has already ended')
    measured=os.environ.get('FORESTCRAFT_MEASURE_ASSIGNMENT')=='1'
    high_mem=variant=='T4' or (not measured and (variant=='H100' or (d/'allocation-attempts.jsonl').is_file()))
    if variant=='L4':
        alternatives={}
        for cls in ('g4','h100'):
            history=(w/('hardware-'+cls)/'allocation-attempts.jsonl').read_text().splitlines()
            entries=[json.loads(line) for line in history]
            assert entries and not any(v['successful'] for v in entries)
            alternatives[cls]=[dict(exit=v['exit'],error=v.get('error'),rate=v['observed_rate_delta']) for v in entries]
        cpu=read(perf/'cpu-collectors/summary.json')
        save(out/'capacity-evidence.json',dict(alternatives=alternatives,collector_cpu={
            k:dict(cpu_count=v['cpus'],game_busy_cores=v['busy_cores']['native_game'],policy_busy_cores=v['busy_cores']['policy_actor'])
            for k,v in cpu.items()},previous_marginal=read(perf/'hardware/comparison-l4-replacement.json')['additional_effective_steps_per_extra_CU'],
            observed_collection_wait=current['wait_share'],purpose='Test a further upgrade against the remaining saturated CPU collectors.'))
    info=request(variant,name=name,h=d,report=out,high_mem=high_mem,measured_request=measured)
    save(out/'request-result.json',info)
    if info['successful']:
        save(out/'rationale.json',dict(existing_collector=read(perf/'hardware/calibration.json')['chosen']['generated_decisions_per_second'],
            cluster_sps=current['cluster_sps'],collection_share=current['wait_share'],primary='sv-elf',fixed_reference_version=1784,
            reference_layout='two CUDA actors with 24 environments each',canonical_sources_during_pilot='untouched'))
    return info
def install():
    gate();module('install-candidate.py').main(name=name,h=d,report=out,unit=unit)
def stage_reference():
    paths={'frozen-actor.pt':h/'frozen-reference/actor.pt','frozen-course.json':h/'frozen-reference/course.json'}
    assert sha(paths['frozen-actor.pt'])=='81c6e42e788e2b35d1113511386189e20f06a0d6ac6743882590f45e06369609'
    owners=read(c/'campaign-ownership.json')
    tag=owners['tag'];boot=owners['colab'][name]['boot']
    pre="""from pathlib import Path
import hashlib,json,os,shutil,sys
b=Path('/content/sv_rl');d=b/'candidate/pilot';d.mkdir(exist_ok=True)
assert (b/'.forestcraft-campaign-id').read_text().strip()==tag and Path('/proc/sys/kernel/random/boot_id').read_text().strip()==boot
p=d/member
def sha(f):
 with f.open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()
"""
    result={}
    for member,src in paths.items():
        digest=sha(src)
        code=f"member={member!r}\ndigest={digest!r}\nboot={boot!r}\ntag={tag!r}\n"+pre
        if remote(name,code+"print(p.is_file() and sha(p)==digest)").strip()!=b'True':
            script=code+"""tmp=p.with_suffix('.incoming')
with tmp.open('wb') as f:shutil.copyfileobj(sys.stdin.buffer,f,length=1<<20)
assert sha(tmp)==digest
os.replace(tmp,p)
"""
            with src.open('rb') as stream:
                transfer=subprocess.run(ssh(name)+[shlex.join(['python3','-c',script])],stdin=stream,capture_output=True,timeout=360)
            if transfer.returncode:raise RuntimeError('Frozen actor reference transfer failed')
        result[member]=digest
    save(out/'frozen-inputs.json',result)
def task(action):
    return invoke(action,name=name,h=d,out=out,unit=mon)
def release(reason):
    assert reason
    if (out/'candidate-release.json').exists() and read(out/'candidate-release.json').get('confirmed_absent'):
        return read(out/'candidate-release.json')
    result=module('release-candidate.py').release(reason,name=name,out=out,suffixes=('monitor-gpu2','tunnels-gpu2'))
    subprocess.run(['systemctl','--user','stop','--no-block','forestcraft-'+variant.lower()+'-probe-expiry.timer'],capture_output=True)
    return result
def pilot_decision():
    trial=read(out/'calibration.json')
    ref=read(perf/'hardware/calibration.json')
    if variant=='T4':
        current=trial['chosen'];refs=[a for a in ref['pilots'] if a['device']=='cuda' and a['envs_per_actor']==current['envs_per_actor']]
        if not refs:
            rate=read(out/'allocated-hardware.json')['cost_delta_from_preallocation']
            receipt=dict(actual_gpu=trial['hardware']['gpu'],candidate_rate_per_hour=rate,candidate_best_per_s=current['generated_decisions_per_second'],candidate_layout=current['envs_per_actor'],matched_layout=False,reason='No prior L4 measurement at this memory-limited shape.')
            save(out/'isolated-comparison.json',receipt);return receipt
        prior=refs[0]
    else:current=trial['matched_L4_configuration'];prior=ref['chosen']
    for key in ('device','actors','envs_per_actor','weights_sha256','policy','epoch','seed','actual_env_processes','warm_seconds','invalid_frames'):
        assert current[key]==prior[key],key
    assert min(current['elapsed'],prior['elapsed'])>=240
    rate=read(out/'allocated-hardware.json')['cost_delta_from_preallocation']
    l4rate=read(perf/'hardware/allocated-hardware.json')['cost_delta_from_preallocation']
    fastest=trial['chosen']['generated_decisions_per_second'];base=prior['generated_decisions_per_second']
    params=dict(actual_gpu=trial['hardware']['gpu'],L4_rate_per_hour=l4rate,candidate_rate_per_hour=rate,L4_frozen_generated_per_s=base,
                candidate_same_layout_per_s=current['generated_decisions_per_second'],candidate_best_per_s=fastest,
                frozen_generated_per_CU_candidate=3600*fastest/rate,frozen_generated_per_CU_l4=3600*base/l4rate,
                l4_layout=prior['envs_per_actor'],candidate_layout=trial['chosen']['envs_per_actor'])
    save(out/'isolated-comparison.json',params);return params
def driver():
    info=allocate()
    if not info['successful']:
        print('Provider did not allocate this GPU.',info.get('error'),flush=True);return
    print(variant,'rate increment',info['observed_rate_delta'],flush=True)
    timer='forestcraft-'+variant.lower()+'-probe-expiry'
    if subprocess.run(['systemctl','--user','is-active','--quiet',timer+'.timer']).returncode:
        subprocess.run(['systemd-run','--user','--unit='+timer,'--on-active=65m','--setenv=FORESTCRAFT_TRIAL_GPU='+variant,sys.executable,str(Path(__file__).resolve()),'expire'],check=True)
    install();stage_reference()
    print(task('calibrate'),flush=True)
    while True:
        v=task('status')
        if v.get('calibration'):break
        if not v.get('pilot_live'):raise RuntimeError('The isolated native pilot exited before recording a result')
        print('Verified isolated GPU pilot;',list(v.get('measurements',{})),flush=True)
        time.sleep(32)
    print(pilot_decision(),flush=True)
if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('action',choices=('driver','allocate','install','reference','status','calibrate','collect','release','expire','decision'));parser.add_argument('--reason')
    a=parser.parse_args()
    if a.action=='driver':driver()
    elif a.action=='allocate':print(allocate())
    elif a.action=='install':install()
    elif a.action=='reference':stage_reference()
    elif a.action=='release':print(release(a.reason)['confirmed_absent'])
    elif a.action=='expire':
        if not (out/'retention-decision.json').exists():print(release('Bounded isolated capacity trial ended without a retention decision.')['confirmed_absent'])
    elif a.action=='decision':print(pilot_decision())
    else:
        rec=task(a.action);print(({k:rec.get(k) for k in ('pilot_live','production_live','current')} if a.action=='status' else rec))

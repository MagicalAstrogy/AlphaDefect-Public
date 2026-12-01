"""Counterbalance two live engine builds on the same GPU using committed per-rank rows."""
import argparse
import json
import statistics
import subprocess
import sys
import time
from pathlib import Path

w=Path(__file__).resolve().parent;sys.path[:0]=[str(w),str(w.parent/'hardware')]
from canary import switch,remote,save,node,out,r
from window import native,analyze
from compare import folder
def read(p):return json.loads(p.read_text())
def actual(phase):
    report=read(out/(phase+'-switch.json'))
    code=r"""
from pathlib import Path
import hashlib,json,os,psutil
b=Path('/content/sv_rl');w=b/'candidate/listener-canary';d=w/phase
primary=psutil.Process(int((b/'collector.pid').read_text()))
assert primary.pid==expected_pid
result={}
for rank in (700,701):
 f=d/f'actor-{rank}.json'
 if not f.is_file():continue
 a=json.loads(f.read_text());child=psutil.Process(a['pid'])
 assert child.ppid()==primary.pid
 if rank==treated:dll=w/'Sts2Headless.dll'
 else:dll=b/'candidate/release/game-v0.114.0/engine/Sts2Headless/bin/Release/net9.0/Sts2Headless.dll'
 assert a['trial_dll']==(str(dll) if rank==treated else None)
 game=b/'candidate/release/game-v0.114.0/game/v0.114.0'
 lib=game/'mods/STS2-RitsuLib/compat/0.114.0/STS2-RitsuLib.Runtime.dll'
 engines=[]
 for q in child.children(recursive=True):
  try:
   if q.name()=='dotnet' and str(dll) in q.cmdline() and 'serve' in q.cmdline():
    lines=Path('/proc',str(q.pid),'maps').read_text().splitlines()
    if any(l.endswith(' '+str(lib)) and l.split()[4]==str(lib.stat().st_ino) for l in lines):engines.append(q.pid)
  except (FileNotFoundError,psutil.NoSuchProcess):pass
 result[rank]=dict(actor_pid=child.pid,actual_engines=len(engines),engine_pids=engines,dll_sha256=hashlib.sha256(dll.read_bytes()).hexdigest(),treated=(rank==treated))
st=b/'runs/collector/collector.json'
v=json.loads(st.read_text()) if st.is_file() else {}
print(json.dumps(dict(pid=primary.pid,ranks=result,version=v.get('version'),start=v.get('started'),actual_start=primary.create_time(),restarts=v.get('restarts'))))
"""
    treated=700 if phase=='paired-a' else 701
    return json.loads(remote(node,f'phase={phase!r}\ntreated={treated}\nexpected_pid={report["pid"]}\n'+code,timeout=40))
def measure(phase):
    label='engine-'+phase;proof=out/(phase+'-native.json')
    if (folder/(label+'.json')).exists():return read(folder/(label+'.json'))
    if not (out/(phase+'-switch.json')).exists():switch(phase)
    if not proof.exists():
        deadline=time.monotonic()+360
        while time.monotonic()<deadline:
            state=actual(phase);ranks=state['ranks']
            if len(ranks)==2 and all(v['actual_engines']==24 for v in ranks.values()) and state['start'] and state['start']>=state['actual_start']-1 and state['restarts']==0:
                assert len({v['dll_sha256'] for v in ranks.values()})==2
                assert set(r['dll_sha256'] for r in ranks.values())==set(read(out/(phase+'-switch.json'))['sha256'])
                cut=native(2**31)['version']
                save(proof,dict(phase=phase,actual=state,cutoff=cut));print(phase,'48 mapped native engines; policy cutoff',cut,flush=True);break
            print(phase,'native engines by rank',{k:v['actual_engines'] for k,v in ranks.items()},flush=True);time.sleep(12)
        else:raise RuntimeError('Insufficient verified actor processes on the existing collector')
    bound=read(proof)['cutoff']
    while True:
        try:
            value=analyze(label,['700','701'],bound,600,['200','201'])
        except (OSError,RuntimeError,subprocess.SubprocessError,json.JSONDecodeError) as exc:
            print(phase,'waiting for monitoring transport',type(exc).__name__,flush=True);time.sleep(20);continue
        print(value,flush=True)
        if value.startswith('COMPLETE'):break
        time.sleep(30)
    final=actual(phase)
    assert all(final['ranks'][k]['actor_pid']==v['actor_pid'] and final['ranks'][k]['actual_engines']==24 for k,v in read(proof)['actual']['ranks'].items())
    assert final['restarts']==0
    save(out/(phase+'-end.json'),final)
    return read(folder/(label+'.json'))
def compare():
    stages=[]
    for phase,treated in [('paired-a','700'),('paired-b','701')]:
        v=read(folder/('engine-'+phase+'.json'));assert not v['unconfirmed_partial_updates']
        dt=v['window']['last_time']-v['window']['first_time']
        counts=v['confirmed_ppo_by_rank'];assert dt>=600 and sum(counts.values())==v['window']['steps']
        control='701' if treated=='700' else '700'
        stages.append(dict(phase=phase,versions=[v['window']['start_version'],v['window']['end_version']],dt=dt,treated_rank=treated,control_rank=control,
                    treated_rows=counts[treated],control_rows=counts[control],treated_sps=counts[treated]/dt,control_sps=counts[control]/dt,
                    cluster_sps=v['window']['steps']/dt,other_rows=sum(counts.values())-counts[treated]-counts[control]))
    relative=statistics.geometric_mean(s['treated_sps']/s['control_sps'] for s in stages)
    decision=dict(stages=stages,ratio_adjusted_for_rank=relative,both_arms_positive=all(s['treated_sps']>s['control_sps'] for s in stages),
                  source='Independent committed per-rank PPO rows at simultaneous 24-environment CUDA actors. Each rank used each native build once.')
    save(out/'paired-cross-comparison.json',decision);return decision
if __name__=='__main__':
    smoke=read(w/'pair-smoke/verified.json');assert all(x['native_engines']==2 and x['decisions']>0 for x in smoke.values())
    save(out/'paired-split-smoke.json',smoke)
    for name in ('paired-a','paired-b'):measure(name)
    print(json.dumps(compare()),flush=True)

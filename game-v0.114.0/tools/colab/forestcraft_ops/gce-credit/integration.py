"""Produce an attribution receipt from completed PPO updates and sampled guest counters."""
import os
from pathlib import Path
import json,hashlib,time,statistics,subprocess

PROJECT_ROOT = Path(
    os.environ.get("FORESTCRAFT_PROJECT_ROOT") or Path(__file__).resolve().parents[4]
).expanduser().resolve()

d=Path(__file__).resolve().parent
p=PROJECT_ROOT / "python/runs/forestcraft_colab"
out=p/'collectors/gce-singapore'
def rows(f):
    with f.open('rb') as buf:return [json.loads(b) for b in buf if b.endswith(b'\n')]
def doc(f):return json.loads(f.read_text())
allrows=rows(p/'log.jsonl')
handoff=doc(p/'memory_update/switch.json')['version']
after=[r for r in allrows if r['version']>handoff]
assert [r['version'] for r in after]==list(range(handoff+1,after[-1]['version']+1))
ranks={str(i) for i in (500,501,502)}
all_ranks=set().union(*(r['rank_lag'].keys() for r in after))
remote={k for k in all_ranks if int(k)>=100}
prior=remote-ranks
assert remote==ranks|{'100','101','200','201','300','301'}
def received(r,k):return r['rank_lag'].get(k,[0,0,0])[0]
def fresh(r,k):
    raw,stale,_=r['rank_lag'].get(k,[0,0,0])
    return raw-stale
witnesses=[]
for r in after:
    accepted={k:fresh(r,k) for k in sorted(ranks)}
    proved=max(0,r['remote_used']-r.get('macro_deferred',0)-sum(fresh(r,k) for k in prior))
    if all(accepted.values()) and proved:
        witnesses.append(dict(version=r['version'],total_steps=r['total_steps'],fresh_incoming_by_rank=accepted,
                              remote_used=r['remote_used'],remote_bad=r['remote_bad'],macro_deferred=r.get('macro_deferred',0),
                              prior_remote_fresh=sum(fresh(r,k) for k in prior),new_node_used_at_least=proved))
assert witnesses
tot=sum(r['remote_used'] for r in after)
raw={k:sum(received(r,k) for r in after) for k in remote}
ends=after[-1]['version']
low={k:max(0,tot-sum(v for alt,v in raw.items() if alt!=k)) for k in sorted(ranks)}
window=json.loads(subprocess.check_output(['python3',str(d.parent/'capacity.py'),'364',str(ends)],text=True))
window['fresh_received_by_rank']=window.pop('used_by_rank')
history=rows(out/'history.jsonl')
h=[r for r in history if window['first_time']<=r['observed_at']<=window['last_time'] and r.get('actual_shape',{}).get('live_engines')==30]
if len(h)<2:raise SystemExit('Waiting for guest counters')
secs=h[-1]['observed_at']-h[0]['observed_at']
egress=(h[-1]['tx_bytes']-h[0]['tx_bytes'])*3600/secs/2**30
ingress=(h[-1]['rx_bytes']-h[0]['rx_bytes'])*3600/secs/2**30
last=history[-1];assert last['live'] and last['status'].get('connected') and last['actual_shape']['live_engines']==30 and last['status'].get('weight_delta')
r=dict(produced=time.time(),first_proven_update=witnesses[0],most_recent_proven_update=witnesses[-1],
       committed_updates_with_new_node_proof=len(witnesses),new_node_actual_steps_lower_bound_across_those_updates=sum(w['new_node_used_at_least'] for w in witnesses),
       attribution='Each completed update uses at least remote_used minus fresh incoming from all previous remote ranks minus every deferred step. rank_lag counts before macro deferral.',
       per_rank_proof=dict(start_version=handoff+1,end_version=ends,all_remote_steps_used=tot,all_remote_received_by_rank=raw,
                             used_lower_bound=low,evidence='This learner started with an empty macro-defer buffer. Each received step can contribute at most once to remote_used across these batch records. Subtract all raw steps from every other remote rank, including stale steps.'),
       current_guest=last,observed_traffic=dict(seconds=round(secs,1),egress_gib_per_h=round(egress,3),ingress_gib_per_h=round(ingress,3)),
       contiguous_window=window,baseline=doc(p/'memory_update/throughput.json'))
tmp=out/'integration.tmp';tmp.write_text(json.dumps(r,indent=2)+'\n');tmp.replace(out/'integration.json')
print(json.dumps(dict(v=ends,lower_bounds=low,new_node_steps_at_least=r['new_node_actual_steps_lower_bound_across_those_updates'],updates=len(witnesses),rates=[window['steps_per_second'],window.get('mean_gpu'),window.get('gpu_peak_gib'),window.get('collectors',{}).get('gce-singapore')],traffic=r['observed_traffic'])))

"""Attribute canonical wall-clock gaps and estimate the bounded checkpoint staging capacity on this trace."""
import os
import collections
import json
import math
from pathlib import Path
import statistics

PROJECT_ROOT = Path(
    os.environ.get("FORESTCRAFT_PROJECT_ROOT") or Path(__file__).resolve().parents[5]
).expanduser().resolve()

here=Path(__file__).resolve().parent
root=PROJECT_ROOT / "python/runs/forestcraft_colab"
start=12185;end=13740

def stat(x):
    s=sorted(x);return dict(n=len(s),median=statistics.median(s),p95=s[math.ceil(.95*len(s))-1],max=max(s),above8=sum(v>8 for v in s))


def main():
    rows=[]
    with (root/'log.jsonl').open() as stream:
        for line in stream:
            v=json.loads(line)
            if start-1<=v['version']<=end:
                rows.append({k:v[k] for k in ('time','version','total_steps','t_learn','t_collect','t_prep')})
    assert [r['version'] for r in rows]==list(range(start-1,end+1))
    times=[];residues=collections.defaultdict(list)
    for a,b in zip(rows,rows[1:]):
        wall=b['time']-a['time'];residual=wall-b['t_learn']-b['t_prep']-b['t_collect'];slot=a['version']%5
        # Exclude the first step on the resumed trainer from these runtime timings.
        if b['version']==start:continue
        times.append((a['version'],wall,residual));residues[slot].append(residual)
    overhead=statistics.median(v for k,a in residues.items() if k for v in a)
    sims={};size=(root/'latest.pt').stat().st_size
    for capacity in (1,2,4,8,12):
        cpu=disk=blocked=0.;inflight=collections.deque();peak=0
        for v,wall,residual in times:
            if v%5==0:
                # Model the save-associated residual as one disk transaction. Shared I/O and synchronous capture can differ in a live trial.
                service=max(0.,residual-overhead)
                while inflight and inflight[0]<=cpu:inflight.popleft()
                if len(inflight)==capacity:
                    delay=max(0.,inflight.popleft()-cpu);blocked+=delay;cpu+=delay
                disk=max(disk,cpu)+service;inflight.append(disk);peak=max(peak,len(inflight));cpu+=wall-service
            else:cpu+=wall
        sims[str(capacity)]=dict(blocked_seconds=blocked,last_pending_seconds=max(0,disk-cpu),peak_inflight=peak,
                                 upper_serialized_gib=capacity*size/2**30)
    doc=dict(range=[start+1,end],observations=stat([v for _,_,v in times]),residual_by_preceding_version_mod5={k:stat(v) for k,v in residues.items()},
             largest=[dict(after=v,interval_s=round(w,3),unattributed_s=round(s,3)) for v,w,s in sorted(times,key=lambda q:-q[2])[:12]],
             bounded_fifo_simulation=sims,assumption='Trace sensitivity only. Actual disk service, capture time, and shared-device contention require the native observation and a real field comparison.')
    target=root/'performance_5000/checkpoint-io/timing.json';target.parent.mkdir(parents=True,exist_ok=True);target.write_text(json.dumps(doc,indent=2)+'\n')
    print(doc['largest'][:3],sims)

if __name__=='__main__':main()

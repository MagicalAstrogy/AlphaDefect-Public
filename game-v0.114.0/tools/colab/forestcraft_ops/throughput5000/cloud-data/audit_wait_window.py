"""Compare committed updates around the direct-manager change on the same G4 learner."""
import json
from pathlib import Path
import sys
import time

here=Path(__file__).resolve().parent
t=here.parent
sys.path.insert(0,str(t/"shadowverse-bosses"))
from package_course import read, run, save
from stage_course import m

def main():
    source=read(t/"shadowverse-bosses"/"g4-started.json")
    directory=Path(read(t.parent/"active-direct-state.json")["directory"])
    current=read(directory/"active.json")
    pair=current["pair"];start=current["started"]
    assert source["at"]<start-605
    while time.time()<start+735:
        time.sleep(min(30,start+735-time.time()))
    route=read(directory/"awaiting-ppo.json")
    assert read(directory/"active.json")["pair"]==route["pair"]==pair and route["ack_count"]>0
    script="""from bisect import bisect_left,bisect_right
from pathlib import Path
import json
b=Path('/content/sv_rl');p=b/'runs/forestcraft/log.jsonl'
assert int((b/'forestcraft-job.pid').read_text())==pid
with p.open('rb') as stream:
 stream.seek(max(0,p.stat().st_size-32000000));rows=[json.loads(x) for x in stream.read().splitlines()[1:] if x]
ts=[r['time'] for r in rows]
def window(lo,hi):
 assert 0<=lo<hi<len(ts) and ts[hi]-ts[lo]>=600 and rows[lo]['version']>version
 selected=rows[lo+1:hi+1]
 assert all(r['version']==rows[lo]['version']+j for j,r in enumerate(selected,1))
 elapsed=ts[hi]-ts[lo];steps=sum(r['total_steps']-rows[lo+j-1]['total_steps'] for j,r in enumerate(selected,1) if r['epochs'] and not r['nan_skipped'])
 return dict(versions=[rows[lo]['version'],rows[hi]['version']],seconds=elapsed,effective_steps=steps,effective_sps=steps/elapsed,
             remote_fresh_rows=sum(r['remote_used'] for r in selected),dropped_as_stale=sum(r['stale_steps'] for r in selected),
             learner_wait=sum(r['t_collect'] for r in selected)/elapsed,skipped=sum(not r['epochs'] or r['nan_skipped'] for r in selected))
end=bisect_right(ts,cut)-1;begin=bisect_left(ts,cut+115)
print(json.dumps(dict(before=window(bisect_right(ts,ts[end]-600)-1,end),after=window(begin,bisect_left(ts,ts[begin]+600)))))
"""
    values=dict(pid=source["pid"],version=source["version"],cut=start)
    table=json.loads(m.remote(m.leader,"\n".join(f"{k}={v!r}" for k,v in values.items())+"\n"+script,timeout=40))
    table.update(learner_pid=source["pid"],native=source["native"],pair=pair,continuous_actor_pid=route["actor_pid"],
                 acknowledged_snapshots=route["ack_count"],waiting_for_exact_rank_journal=True,at=time.time())
    save(here/"audit-wait-window.json",table)
    save(run/"performance_5000/cloud-data/audit-wait-window.json",table)

if __name__=="__main__":main()

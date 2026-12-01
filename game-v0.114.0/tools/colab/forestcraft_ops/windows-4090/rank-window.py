"""Account for all observed 8xx ranks across a contiguous interval of completed optimizer updates."""
import json
import sys
import time
from pathlib import Path

w=Path(__file__).resolve().parent;c=w.parent
sys.path[:0]=[str(c/"ritsu-06161"),str(c/"throughput5000/hardware")]
from stage import root,save
from window import native
r=root/"python/runs/forestcraft_colab"
out=r/"collectors/windows-4090"

def collect():
    state=native(1535)
    audit={row["version"]:row for row in state["records"]}
    official={}
    with (r/"log.jsonl").open("rb") as f:
        for line in f:
            if line.endswith(b"\n"):
                x=json.loads(line)
                if x["version"]>=1535:
                    official[x["version"]]={k:x[k] for k in ("time","total_steps","remote_used","nan_skipped","epochs")}
    certified={}
    for v in sorted(audit.keys()&official.keys()):
        if v-1 not in official:continue
        a=audit[v];s=official[v]
        assert a["steps"]==s["total_steps"] and a["rows"]==s["total_steps"]-official[v-1]["total_steps"]==sum(x[0] for x in a["ranks"].values())
        assert a["epochs"]==s["epochs"] and a["skipped"]==s["nan_skipped"]==0
        assert s["remote_used"]==sum(x[0] for k,x in a["ranks"].items() if int(k)>=100)
        certified[v]=a
    present=sorted({k for a in certified.values() for k,x in a["ranks"].items() if 800<=int(k)<900 and x[0]>0},key=int)
    for k in present:
        dest=out/(f"rank-{k}-first-ten-minutes.json")
        if dest.exists():continue
        anchor=next(v for v,a in certified.items() if a["ranks"].get(k,[0])[0]>0)
        end=next((v for v in certified if official[v]["time"]>=official[anchor]["time"]+600),None)
        if end is None:continue
        assert all(v in certified for v in range(anchor+1,end+1))
        total=official[end]["total_steps"]-official[anchor]["total_steps"]
        span=range(anchor+1,end+1)
        all_ranks=sorted({i for v in span for i in certified[v]["ranks"]},key=int)
        rows={i:sum(certified[v]["ranks"].get(i,[0])[0] for v in span) for i in all_ranks}
        assert sum(rows.values())==total
        wall=official[end]["time"]-official[anchor]["time"]
        save(dest,dict(rank=k,first_committed_version=anchor,first_committed_rows=certified[anchor]["ranks"][k][0],
                       first_time=official[anchor]["time"],through_version=end,through_time=official[end]["time"],
                       elapsed=wall,cluster_committed_steps=total,cluster_effective_steps_per_second=total/wall,
                       confirmed_rows_by_rank=rows,attributed_steps_per_second=rows.get(k,0)/wall,
                       proofofuse="First full optimizer pass and committed learner counters, online updates after the first accepted batch."))
    return state["version"],present

if __name__=="__main__":
    while not (r/"mastery-release.json").is_file():
        try:
            v,seen=collect();print(v,seen,flush=True)
        except (RuntimeError,OSError,ValueError) as exc:print(type(exc).__name__,flush=True)
        if all((out/(f"rank-{k}-first-ten-minutes.json")).is_file() for k in (800,801,802)):break
        time.sleep(45)

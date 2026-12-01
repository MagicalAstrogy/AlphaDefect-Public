"""Replicate the earlier ensemble comparison on disjoint whole games before fitting a single policy."""
import fcntl
import json
from pathlib import Path
import subprocess
import sys
import time
import probability_pool as pilot
from probability_pool import t,here,read,save,sha,lab,quality,release
out=pilot.out.parent/"probability-confirmation"
out.mkdir(exist_ok=True)
def design():
    first=pilot.design();result=read(pilot.out/"result.json")
    assert result["n"]==96 and result["gained"]==9 and result["lost"]==4
    seeds=[f"FOREST-PROB-REPLICATION-{i:03d}" for i in range(256)]
    assert not set(seeds)&set(first["seeds"])
    d=dict(first,seeds=seeds,pilot_result=sha(pilot.out/"result.json"),
         comparison="Same three frozen EMA policies and latest individual control as the first 96-seed comparison. All 256 new seeds count, including nonfinishes. Do not treat this teacher as a single trained model.")
    if (out/"design.json").exists():assert read(out/"design.json")==d
    else:save(out/"design.json",d)
    return d
def main():
    d=design()
    if len(sys.argv)>1:
        arm=sys.argv[1];directory=out/arm;directory.mkdir(exist_ok=True)
        save(directory/"design.json",d)
        quality.examine("after",d,lab=lab,report=directory,spec=release,wrap_model=pilot.wrap if arm=="teacher" else None,
                        loop_log=str(here/"probability-confirmation-loops"/arm/"loops.jsonl"))
        return
    for arm in ("teacher","control"):
        (here/"probability-confirmation-loops"/arm).mkdir(exist_ok=True,parents=True)
        with (t/"boss-confirmation/native-study-slot.lock").open("a") as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            if not (out/arm/"after.json").exists():subprocess.run([sys.executable,"-u",__file__,arm],check=True)
    import numpy as np
    source={};stats={}
    for arm in ("teacher","control"):
        stats[arm]=read(out/arm/"after.json")
        f=out/arm/"after-runs.jsonl";assert sha(f)==stats[arm]["per_seed"]
        source[arm]={r["seed"]:r for l in f.open() if (r:=json.loads(l))}
        assert set(source[arm])==set(d["seeds"])
    delta=np.array([int(source["teacher"][s]["win"])-int(source["control"][s]["win"]) for s in d["seeds"]])
    ids=np.random.default_rng(472041).integers(len(delta),size=(8000,len(delta)))
    save(out/"result.json",dict(design=sha(out/"design.json"),n=len(delta),sums={k:v["run"] for k,v in stats.items()},
         gained=int(sum(delta>0)),lost=int(sum(delta<0)),paired_win_difference=float(delta.mean()),
         paired_bootstrap_95=np.quantile(delta[ids].mean(1),[.025,.975]).tolist(),at=time.time()))
if __name__=="__main__":main()

"""Measure a probability-averaged teacher on fresh Forestcraft runs before fitting a single student."""
import collections
import fcntl
import json
from pathlib import Path
import subprocess
import sys
import time

here=Path(__file__).resolve().parent
t=here.parent
sys.path.insert(0,str(t/"macro-cuts"))
import quality
from release_cut import read,save,sha,root,run

lab=t/"pair-practice/checkpoints"
pins=[t/"macro-cuts/quality/after.pt",lab/"before.pt",lab/"after.pt"]
out=run/"performance_5000/learning-diagnostics/probability-ensemble"
release=read(t/"closed-hand/g4-release.json")
out.mkdir(exist_ok=True)


def design():
    owners=[read(p.with_suffix(".json")) for p in pins]
    assert [m["version"] for m in owners]==[22065,23820,25130] and all(sha(p)==m["sha"] for p,m in zip(pins,owners))
    cfg=read(Path(release["directory"])/"extracted"/release["config_member"])
    d=dict(members=owners,member_rule="Three chronological off-machine intervention boundaries, including their latest EMA as the control.",
           teacher="Unweighted mean of legal action probabilities, followed by identical merged-greedy selection.",
           native=release["native"],ascension=10,archetypes=cfg["active_archetypes"],boss_seeds={},
           comparator="Latest individual EMA at v25130 on the same corrected native and exactly the same unseen whole-game seeds.",
           seeds=[f"FOREST-PROBABILITY-TEACHER-{v:03d}" for v in range(96)],implementation=sha(root/"tools/ability_test.py"))
    if (out/"design.json").exists():assert read(out/"design.json")==d
    else:save(out/"design.json",d)
    return d


def wrap(latest):
    import torch
    from sts2rl.model import PolicyValueNet,load_state
    sys.path.insert(0,str(root/"tools"))
    from ability_test import EnsembleNet
    others=[]
    for p in pins[:-1]:
        ck=torch.load(p,map_location="cpu",mmap=True,weights_only=False)
        assert len(ck["ema"])==162 and all(getattr(latest.cfg,k)==v for k,v in ck["config"]["model"].items())
        net=PolicyValueNet(latest.cfg).eval()
        load_state(net,{k:ck["ema"].get(k,v).to(v.dtype) for k,v in ck["state"].items()})
        others.append(net)
        del ck
    return EnsembleNet([*others,latest],method="prob").eval()


def evaluate(arm):
    d=design();dest=out/arm;dest.mkdir(exist_ok=True)
    save(dest/"design.json",d)
    quality.examine("after",d,lab=lab,report=dest,spec=release,wrap_model=wrap if arm=="teacher" else None)


def inspect_unfinished(arm):
    d=design()
    origin=out/arm
    rows=origin/"after-runs.jsonl"
    assert sha(rows)==read(origin/"after.json")["per_seed"]
    affected={x["seed"]:x for line in rows.open() if (x:=json.loads(line))["stuck"]}
    case=here/"probability-incidents"/arm
    case.mkdir(parents=True,exist_ok=True)
    results=[]
    if affected:
        subset=dict(d,seeds=list(affected))
        save(case/"design.json",subset)
        quality.examine("after",subset,lab=lab,report=case,spec=release,wrap_model=wrap if arm=="teacher" else None,
                        loop_log=str(case/"loops.jsonl"))
        raw=case/"engine.log"
        failures={}
        for line in raw.open():
            if line.startswith("[stuck-detail]"):
                item=json.loads(line.partition("] ")[2])
                failures[json.loads(item["reset"])["seed"]]=item
        for line in (case/"after-runs.jsonl").open():
            x=json.loads(line);failure=failures.get(x["seed"])
            results.append(dict(seed=x["seed"],previous=affected[x["seed"]],replayed=x,
                       actions=len(failure["actions"]) if failure and isinstance(failure.get("actions"),list) else None,
                       native_error=(failure.get("error") or failure.get("context") or "").splitlines()[:7] if failure else None))
    save(out/(arm+"-unfinished.json"),dict(native=release["native"],source=sha(rows),cases=results,at=time.time()))


def supervise_unfinished():
    for arm in ("control","teacher"):
        while not (out/arm/"after.json").exists():
            if read(run/"archetypes_state.json")["mastered"]:return
            time.sleep(25)
        with (t/"boss-confirmation/native-study-slot.lock").open("a") as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            if not (out/(arm+"-unfinished.json")).exists():
                subprocess.run([sys.executable,"-u",__file__,"inspect",arm],check=True)


def main():
    if sys.argv[1:2]==["unfinished"]:
        supervise_unfinished();return
    if sys.argv[1:2]==["inspect"]:
        inspect_unfinished(sys.argv[2]);return
    if len(sys.argv)>1:
        evaluate(sys.argv[1]);return
    d=design()
    while not (t/"closed-hand/tpu-suite.json").is_file():
        if read(run/"archetypes_state.json")["mastered"]:return
        time.sleep(15)
    for arm in ("control","teacher"):
        with (t/"boss-confirmation/native-study-slot.lock").open("a") as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            if not (out/arm/"after.json").is_file():
                subprocess.run([sys.executable,"-u",__file__,arm],check=True)
    import numpy as np
    values=[]
    for arm in ("control","teacher"):
        path=out/arm/"after-runs.jsonl";assert sha(path)==read(out/arm/"after.json")["per_seed"]
        rows={r["seed"]:r for l in path.open() if (r:=json.loads(l))}
        assert set(rows)==set(d["seeds"])
        values.append(rows)
    a,b=values
    diff=np.array([int(b[s]["win"])-int(a[s]["win"]) for s in d["seeds"]])
    boot=np.random.default_rng(74215).choice(diff,(6000,len(diff))).mean(1)
    save(out/"result.json",dict(design=sha(out/"design.json"),n=len(diff),
         sums={arm:read(out/arm/"after.json")["run"] for arm in ("control","teacher")},
         gained=int(sum(diff>0)),lost=int(sum(diff<0)),paired_win_difference=diff.mean().item(),
         paired_bootstrap_95=np.quantile(boot,[.025,.975]).tolist(),at=time.time()))


if __name__=="__main__":main()

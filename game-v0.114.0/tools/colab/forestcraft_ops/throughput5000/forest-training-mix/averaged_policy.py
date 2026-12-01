"""Check five same-lineage EMA checkpoints and their uniform weight average on fresh complete A10 runs."""
import collections
import json
import statistics
import sys
import time
from pathlib import Path

study=Path(__file__).resolve().parent
sys.path.insert(0,str(study.parent/"glade-lesson"))
from quality_probe import (FORESTCRAFT_INITIAL_4, PolicyValueNet, TrainConfig, full_runs, load_state,
                           read, release, run, sha, torch, w)
from build_roles import save

out=run/"performance_5000/learning-diagnostics"
plan_path=out/"averaged-policy-design.json"


def plan():
    if plan_path.exists():
        return read(plan_path)
    rows=read(run/"best/index.json")["best"]
    assert len(rows)==5 and len({r["version"] for r in rows})==5 and all(r["seed_set"]=="EVAL@arch0" for r in rows)
    members=[dict(version=r["version"],file=r["file"],sha=sha(run/"best"/r["file"])) for r in rows]
    before=read(w/"before-exam-design.json")
    assert sha(w/"before-checkpoint.pt")==before["checkpoint_sha256"]
    spec=dict(members=members,reference=before["version"],reference_sha=before["checkpoint_sha256"],native=release["native"],
              seeds=[f"FOREST-POLICY-AVERAGE-{i:03d}" for i in range(48)],archetypes=list(FORESTCRAFT_INITIAL_4),
              arms=["reference","best","average"],method="Equal parameter weights on five existing archived EMA snapshots",
              confirmation_rule="If the average wins at least four more paired games than both individual controls, test independent seeds before any training decision.",
              time=time.time())
    save(plan_path,spec)
    return spec


def load_weights(spec,arm):
    if arm=="reference":
        source=w/"before-checkpoint.pt"
        assert sha(source)==spec["reference_sha"]
        raw=torch.load(source,weights_only=False,mmap=True,map_location="cpu")
        assert raw["version"]==spec["reference"] and len(raw["ema"])==162
        return {k:raw["ema"].get(k,v).to(v.dtype) for k,v in raw["state"].items()}
    targets=spec["members"] if arm=="average" else spec["members"][:1]
    params=[]
    for r in targets:
        source=run/"best"/r["file"]
        assert sha(source)==r["sha"]
        state=torch.load(source,map_location="cpu",weights_only=True,mmap=True)
        assert len(state)==163
        params.append(state)
    if arm=="best":
        return params[0]
    result={}
    for name,first in params[0].items():
        group=[state[name] for state in params]
        assert all(v.shape==first.shape and v.dtype==first.dtype for v in group)
        if first.is_floating_point():
            total=torch.zeros_like(first,dtype=torch.float64)
            for v in group:
                total.add_(v)
            value=total.div_(len(group)).to(first.dtype)
            assert torch.isfinite(value).all()
            result[name]=value
        else:
            assert all(torch.equal(v,first) for v in group)
            result[name]=first
    return result


def test(arm):
    spec=plan()
    assert arm in spec["arms"]
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    cfg=TrainConfig.from_args(["--config",str(run/"config.json")])
    net=PolicyValueNet(cfg.model).eval()
    load_state(net,load_weights(spec,arm))
    # The evaluator receives the same options and caps across arms. The average has no canonical training version.
    design=dict(seeds=spec["seeds"],version=spec["reference"],archetypes=spec["archetypes"])
    rows=full_runs(net,cfg,design,out/("averaged-policy-"+arm+"-runs.jsonl"))
    tally=dict(arm=arm,inputs=spec["members"] if arm=="average" else (spec["members"][:1] if arm=="best" else [spec["reference_sha"]]),
               wins=sum(r["win"] for r in rows),runs=len(rows),stuck=sum(r["stuck"] for r in rows),
               floor_mean=statistics.mean(r["floor"] for r in rows),act3=sum(r["act"]>=2 for r in rows))
    save(out/("averaged-policy-"+arm+".json"),tally)
    print(arm,tally["wins"],tally["floor_mean"],flush=True)


def conclude():
    spec=plan()
    totals={a:read(out/("averaged-policy-"+a+".json")) for a in spec["arms"]}
    per={a:{r["seed"]:r for l in (out/("averaged-policy-"+a+"-runs.jsonl")).read_text().splitlines() if (r:=json.loads(l))}
         for a in spec["arms"]}
    pairs={}
    for a in ("best","reference"):
        assert set(per[a])==set(per["average"])==set(spec["seeds"])
        pairs[a]=dict(collections.Counter(str(int(per[a][s]["win"]))+"->"+str(int(per["average"][s]["win"])) for s in spec["seeds"]))
    save(out/"averaged-policy-result.json",dict(totals=totals,paired_against_average=pairs,
         warrants_confirmation=totals["average"]["wins"]>=max(totals[a]["wins"] for a in ("best","reference"))+4,
         seeds=len(spec["seeds"]),promoted=False,time=time.time()))


if __name__=="__main__":
    if sys.argv[1]=="plan":print(plan()["reference"])
    elif sys.argv[1]=="summarize":conclude()
    else:test(sys.argv[1])

"""Count committed optimizer decisions across the entire TPU change and the later control interruption."""
import json
import os
from pathlib import Path

PROJECT_ROOT = Path(
    os.environ.get("FORESTCRAFT_PROJECT_ROOT") or Path(__file__).resolve().parents[5]
).expanduser().resolve()

here=Path(__file__).resolve().parent
t=here.parent
run=PROJECT_ROOT / "python/runs/forestcraft_colab"
field=here/"field"
def read(p):return json.loads(p.read_bytes())
def since(path,minimum):
    with path.open("rb") as f:
        size=f.seek(0,2);tail=2<<20
        while True:
            start=max(0,size-tail);f.seek(start)
            if start:f.readline()
            first=f.readline()
            if not start or (first and json.loads(first)["version"]<=minimum):
                f.seek(start)
                if start:f.readline()
                return {q["version"]:q for l in f if l.endswith(b"\n") and (q:=json.loads(l))["version"]>=minimum}
            tail*=2

def main():
    design=read(field/"design.json");d=Path(design["direct"])
    initial=read(field/"trial-admission.json");cut=initial["cut"]
    decision=read(field/"completed.json");assert decision["pid"]==initial["pid"]
    owner=read(t/"boss-panel-parity/g4-started.json")
    assert (initial["boot"],owner["boot"],owner["pid"])==(design["boot"],design["learner_boot"],initial["actual"]["learner"])
    ledger=run/"native_updates"/Path(owner["stage"]).name/"ppo-ranks.jsonl"
    commits=since(ledger,cut);metrics=since(run/"log.jsonl",cut)
    def section(a,b):
        assert a<b and set(range(a+1,b+1)) <= (metrics.keys()&commits.keys())
        rows=[commits[v] for v in range(a+1,b+1)]
        accepted=[r.get("ranks",{}).get("900",{}).get("used",0) for r in rows]
        steps=metrics[b]["total_steps"]-metrics[a]["total_steps"]
        assert steps==sum(r["rows"] for r in rows)
        elapsed=metrics[b]["time"]-metrics[a]["time"]
        return dict(after_version=a,to_version=b,seconds=elapsed,steps=steps,valid_sps=steps/elapsed,
                    rank900_steps=sum(accepted),rank900_valid_sps=sum(accepted)/elapsed,
                    updates=len(rows),updates_with_rank900=sum(n>0 for n in accepted))
    end=read(field/"trial-window-3.json")["range"][1]
    slot=read(t/"boss-panel-parity/disconnected-stale-control.json")
    witness=read(t/"boss-panel-parity/current-learner-readonly.json")
    assert slot["learner"]==witness["pid"]==owner["pid"]
    old_pair=initial["pair"];old_readings=[json.loads(l) for l in (d/"health.jsonl").open() if l.endswith("\n")]
    old_readings=[r for r in old_readings if r["pair"]==old_pair and r["device"]["pid"]==initial["pid"]]
    last_device=max(r["device"]["at"] for r in old_readings)
    lo=max(v for v,r in metrics.items() if r["time"]<=last_device)
    candidates=(read(f) for f in d.glob("connection-*.json"))
    successor=min((q for q in candidates if q["device"]["pid"]==decision["pid"] and q["pair"]!=old_pair
                   and q["first_ppo"]["version"]>slot["version"]),key=lambda q:q["first_ppo"]["version"])
    through=successor["first_ppo"]["version"]
    if max(metrics)<through or max(commits)<through:return
    result=dict(cut_to_third_window=section(cut,end),steady_windows=read(field/"comparison.json")["after"],
                monitoring_gap=section(lo,through),during_gap_native_read=dict(version=witness["latest_version"],ranks=len(witness["ranks"]),remote_used=witness["remote_used"]),
                old_pair=old_pair,new_pair=successor["pair"],same_tpu=decision["pid"],same_learner=owner["pid"])
    for dest in (field,run/"performance_5000/tpu-recycle/field"):
        out=dest/"whole-operation.json";tmp=out.with_suffix(".new");tmp.write_text(json.dumps(result,indent=2)+"\n");os.replace(tmp,out)
    print(json.dumps(result))

if __name__=="__main__":main()

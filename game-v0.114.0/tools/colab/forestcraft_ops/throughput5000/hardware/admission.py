"""Prove first rollout adoption in the canonical optimizer before releasing the incumbent collector."""
import json
import subprocess
import sys
import time
from pathlib import Path

h=Path(__file__).resolve().parent
sys.path.insert(0,str(h.parent.parent/"ritsu-06161"))
from stage import root,save
from window import native
from operate import invoke
r=root/"python/runs/forestcraft_colab";out=r/"performance_5000/hardware"

def inspect():
    request=json.loads((h/"candidate-intent.json").read_text())
    cutoff=request["cutoff"];ranks=[str(request["rank0"]+i) for i in range(2)]
    current=native(cutoff+1)
    if not current["native"] or not current["audit"]:return "Waiting for learner attribution"
    logs={}
    with (r/"log.jsonl").open("rb") as file:
        for line in file:
            if not line.endswith(b"\n"):continue
            x=json.loads(line)
            if x["version"]>=cutoff:
                logs[x["version"]]={k:x[k] for k in ("total_steps","time","remote_used","nan_skipped","epochs")}
    first={};together=None
    for a in sorted(current["records"],key=lambda s:s["version"]):
        v=a["version"]
        if v not in logs or v-1 not in logs or not any(k in a["ranks"] for k in ranks):continue
        g=logs[v]
        assert a["rows"]==g["total_steps"]-logs[v-1]["total_steps"]==sum(x[0] for x in a["ranks"].values())
        assert a["steps"]==g["total_steps"] and g["remote_used"]==sum(x[0] for k,x in a["ranks"].items() if int(k)>=100)
        assert a["epochs"]==g["epochs"] and a["skipped"]==g["nan_skipped"]
        if a["skipped"] or a["epochs"]<1:continue
        chosen={k:dict(used=a["ranks"][k][0],min_policy=a["ranks"][k][1],max_policy=a["ranks"][k][2]) for k in ranks if k in a["ranks"] and a["ranks"][k][0]}
        recap=dict(version=v,rows=a["rows"],total_steps=a["steps"],epochs=a["epochs"],wall=g["time"],ranks=chosen)
        for k in chosen:first.setdefault(k,recap)
        if all(k in chosen and chosen[k]["min_policy"]>cutoff for k in ranks):
            together=recap;break
    if together is None:return f"Through v{max(logs) if logs else cutoff}, first seen {list(first)}"
    node=invoke("status")
    choice=node["calibration"]["chosen"];s=node["current"] or {}
    assert node["production_live"] and node["production_start"]["rank0"]==request["rank0"]
    if s.get("alive")!=choice["actors"] or s.get("version",-1)<=cutoff:return "Awaiting the real collector status publication"
    assert s["envs"]==choice["envs_per_actor"] and s["restarts"]==0
    save(out/"candidate-admission.json",dict(first_individual=first,first_fresh_together=together,admission_cutoff=cutoff,
         ranks=ranks,device=choice["device"],actors=s["alive"],envs_per_actor=s["envs"],gpu=node["preflight"]["device"],
         runtime=node["production_start"]["release"],source=current["audit"],campaign_learner=current["pid"]))
    print("Accepted",together,flush=True);return "COMPLETE"

if __name__=="__main__":
    while True:
        try:message=inspect()
        except (OSError,subprocess.SubprocessError,RuntimeError) as exc:message=type(exc).__name__
        print(message,flush=True)
        if message=="COMPLETE":break
        time.sleep(25)

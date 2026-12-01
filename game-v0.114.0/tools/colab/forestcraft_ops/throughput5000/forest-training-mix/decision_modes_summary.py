"""Summarize paired native runs without pooling the four policies as independent samples."""
import os
import json
import sys
from pathlib import Path
import numpy as np

PROJECT_ROOT = Path(
    os.environ.get("FORESTCRAFT_PROJECT_ROOT") or Path(__file__).resolve().parents[5]
).expanduser().resolve()

out=PROJECT_ROOT / "python/runs/forestcraft_colab/performance_5000/learning-diagnostics"
design=json.loads((out/"decision-modes-design.json").read_bytes())
explore=sys.argv[1:]==["exploration"]
arms=["sample-both","sample-clean","greedy-macro-explore","greedy-macro"] if explore else design["arms"]
order=design["seeds"];rows={};totals={}
for arm in arms:
    data=[json.loads(l) for l in (out/("decision-modes-"+arm+".jsonl")).read_bytes().splitlines()]
    by_seed={v["seed"]:v for v in data}
    assert len(data)==len(order) and set(by_seed)==set(order) and all(v["arm"]==arm and v["version"]==design["version"] for v in data)
    rows[arm]=[by_seed[s] for s in order]
    totals[arm]=dict(runs=len(data),wins=sum(v["win"] for v in data),mean_floor=float(np.mean([v["floor"] for v in data])),
                     act3=sum(v["act"]>=2 or v["win"] for v in data),stuck=sum(v["stuck"] for v in data))
rng=np.random.default_rng(821774)
sample=rng.integers(len(order),size=(6000,len(order)))
deltas={}
checks=[("sample-both","greedy-macro"),("sample-both","greedy-combat"),("greedy-combat","greedy-both"),("greedy-macro","greedy-both")]
if explore:
    checks=[("sample-both","sample-clean"),("greedy-macro-explore","greedy-macro"),
            ("sample-both","greedy-macro-explore"),("sample-clean","greedy-macro")]
for a,b in checks:
    diff=np.array([v["floor"]-k["floor"] for k,v in zip(rows[a],rows[b])])
    deltas[a+" to "+b]=dict(mean_floor=float(diff.mean()),paired_bootstrap_interval=np.quantile(diff[sample].mean(axis=1),[.025,.975]).tolist(),
                            positive=int((diff>0).sum()),negative=int((diff<0).sum()),ties=int((diff==0).sum()))
result=dict(checkpoint=design["checkpoint"],version=design["version"],native=design["native"],runs_each=len(order),
            totals=totals,contrasts=deltas,training_changed=False)
file=out/("decision-modes-exploration-result.json" if explore else "decision-modes-result.json")
tmp=file.with_suffix(".prepared");tmp.write_text(json.dumps(result,indent=2)+"\n");tmp.replace(file)
print(json.dumps(totals))

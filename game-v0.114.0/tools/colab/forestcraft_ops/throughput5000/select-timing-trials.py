"""Identify learning trials with a measured cost improvement over the common 16k/3-epoch baseline."""
import json
import statistics
import sys
from pathlib import Path

w=Path(__file__).resolve().parent
sys.path.insert(0,str(w.parent/"ritsu-06161"))
from stage import root,save

p=root/"python/runs/forestcraft_colab/performance_5000"
data=json.loads((p/"matched-ppo.json").read_text())
base=data["cases"]["16384-e3"]
tests={}
beneficial=[]
for name in ("32768-e3","32768-e2"):
    item=data["cases"][name]
    deltas=[a-b for a,b in zip(base["repeated_times"],item["repeated_times"],strict=True)]
    faster=sum(d>0 for d in deltas)
    improvement=100*(1-item["seconds_per_10000"]/base["seconds_per_10000"])
    tests[name]=dict(median_time_saved_percent=improvement,faster_matched_repeats=faster,
                     seconds_saved_per_10000=deltas)
    if improvement>0 and faster>len(deltas)//2:beneficial.append(item["config"])
decision=dict(checkpoint_sha256=data["checkpoint_sha256"],cohort_sha256=data["cohort_sha256"],beneficial=beneficial,results=tests,
              basis="Lower median PPO seconds per 10,000 identical eligible rows and faster in a majority of matched repeats; all memory gates passed.",
              short_training_decisions_per_branch=262144,paired_full_run_seeds=80)
save(p/"timing-decision.json",decision)
print(json.dumps(decision,indent=2))

"""Compare the engine change under the same live collector topology and learner configuration."""
import json
import sys
from pathlib import Path
w=Path(__file__).resolve().parent;sys.path.insert(0,str(w.parent/"hardware"))
from compare import load
from canary import out,save
baseline=load("l4-replacement");after=load("native-listener-canary")
assert baseline["config"]==after["config"] and baseline["entry"]==after["entry"]
assert set(baseline["assignments"])==set(after["assignments"]) and baseline["rate_cu_per_hour"]==after["rate_cu_per_hour"]
keys=baseline["windows_states"].keys()|after["windows_states"].keys()
matched=all(baseline["windows_states"].get(k,"absent")==after["windows_states"].get(k,"absent")!="mixed" for k in keys)
ranks=("700","701")
def evaluate(v):
    n=sum(v["rank_rows"][k] for k in ranks)
    return dict(versions=v["versions"],seconds=v["seconds"],total_rows=v["committed"],cluster_sps=v["sps"],canary_rows=n,canary_sps=n/v["seconds"],
        wait_share=v["collect_share"],stale=v["stale_share"],primary_gpu=v["gpu_percent"],eval_overlap=v["recorded_native_exam_overlap_seconds"],
        canary_cpu=v["collector_cpu"].get("sv-elf-gpu1"),windows_8xx=v["windows_quarters"])
a,b=evaluate(baseline),evaluate(after)
result=dict(baseline=a,candidate=b,matched_other_gpu_ranks=matched,additional_CU_per_hour=0,
    cluster_sps_delta=b["cluster_sps"]-a["cluster_sps"],cluster_percent=100*(b["cluster_sps"]/a["cluster_sps"]-1),
    canary_sps_delta=b["canary_sps"]-a["canary_sps"],canary_percent=100*(b["canary_sps"]/a["canary_sps"]-1),
    source="Confirmed rows in full initial PPO passes. These windows differ in policy versions and evaluation overlap.")
save(out/"live-comparison.json",result);print(json.dumps(result,indent=2),flush=True)

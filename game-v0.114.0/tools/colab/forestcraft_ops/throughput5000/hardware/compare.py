"""Compare actual billed Colab rates and committed steps in two production windows."""
import argparse
import json
import math
import sys
from pathlib import Path

here=Path(__file__).resolve().parent;cache=here.parent.parent
sys.path.insert(0,str(cache/"ritsu-06161"))
from stage import root,save
folder=root/"python/runs/forestcraft_colab/performance_5000/hardware"

def load(label):
    if not label.replace("-","").isalnum():raise ValueError("Expected a measurement name")
    rec=json.loads((folder/(label+".json")).read_text());window=rec["window"]
    seconds=window["last_time"]-window["first_time"]
    used=rec["confirmed_ppo_by_rank"]
    assert not rec["unconfirmed_partial_updates"] and sum(used.values())==window["steps"]
    first=rec["settings"]["billing_before"];last=rec["billing_after"]
    assert first["rate_cu_per_hour"]==last["rate_cu_per_hour"] and set(first["active_names"])==set(last["active_names"])
    quarters=rec["windows_4090_rows_per_quarter"]
    pattern={r:["present" if q.get(r,0)>0 else "absent" for q in quarters] for r in rec["observed_8xx_ranks"]}
    fixed_states={r:vals[0] if len(set(vals))==1 else "mixed" for r,vals in pattern.items()}
    exam_intervals=[]
    with (folder.parent.parent/"eval.jsonl").open("rb") as log:
        for line in log:
            if not line.endswith(b"\n"):continue
            exam=json.loads(line)
            lo=max(window["first_time"],exam["time"]-exam["seconds"])
            hi=min(window["last_time"],exam["time"])
            if hi>lo:exam_intervals.append((lo,hi))
    intervals=[]
    for lo,hi in sorted(exam_intervals):
        if intervals and lo<=intervals[-1][1]:intervals[-1][1]=max(hi,intervals[-1][1])
        else:intervals.append([lo,hi])
    ppo=[]
    with (folder.parent.parent/"log.jsonl").open("rb") as log:
        for line in log:
            if line.endswith(b"\n"):
                row=json.loads(line)
                if window["start_version"]<=row["version"]<=window["end_version"]:ppo.append(row["t_ppo"])
    assert len(ppo)==window["end_version"]-window["start_version"]+1
    return dict(label=label,versions=[window["start_version"],window["end_version"]],seconds=seconds,committed=window["steps"],
        sps=window["steps"]/seconds,steps_per_hour=3600*window["steps"]/seconds,rate_cu_per_hour=last["rate_cu_per_hour"],
        rank_rows=used,rank_sps={r:v/seconds for r,v in used.items()},collect_share=window["collect_wall_share"],
        stale_share=window["stale_received_fraction"],gpu_percent=window.get("mean_gpu"),gpu_peak_gib=window.get("gpu_peak_gib"),
        primary_cpu=window.get("primary_cpu"),collector_cpu=window["collectors"],windows_states=fixed_states,
        windows_quarters=quarters,config=rec["settings"]["config_sha"],entry=rec["settings"]["entry"],assignments=last["active_names"],
        recorded_native_exam_overlap_seconds=sum(hi-lo for lo,hi in intervals),
        ppo_p95_seconds=sorted(ppo)[math.ceil(len(ppo)*.95)-1],ppo_max_seconds=max(ppo))

def compare(a,b):
    assert a["config"]==b["config"] and a["entry"]==b["entry"],"Learner configuration changed between windows"
    increment=b["steps_per_hour"]-a["steps_per_hour"];cu=b["rate_cu_per_hour"]-a["rate_cu_per_hour"]
    ranks=a["windows_states"].keys()|b["windows_states"].keys()
    matched=all(a["windows_states"].get(r,"absent")==b["windows_states"].get(r,"absent") for r in ranks)
    matched=matched and "mixed" not in a["windows_states"].values() and "mixed" not in b["windows_states"].values()
    added=sorted(set(b["assignments"])-set(a["assignments"]))
    removed=sorted(set(a["assignments"])-set(b["assignments"]))
    billing_matched=added==["sv-elf-gpu1"] and len(removed)==1 and removed[0] in ("sv-elf-cpu","sv-elf-cpu2","sv-elf-cpu3")
    return dict(baseline=a,treatment=b,windows_participation_matched=matched,
        added_assignments=added,removed_assignments=removed,replacement_billing_matched=billing_matched,
        incremental_effective_steps_per_hour=increment,incremental_cu_per_hour=cu,
        additional_effective_steps_per_extra_CU=increment/cu if cu>0 else None,
        cluster_sps_change=b["sps"]-a["sps"],cluster_sps_change_percent=100*(b["sps"]/a["sps"]-1),
        committed_steps_per_colab_CU=[a["steps_per_hour"]/a["rate_cu_per_hour"],b["steps_per_hour"]/b["rate_cu_per_hour"]],
        comparison_scope="Observed whole-cluster committed training steps. Colab CU totals exclude separately funded GCE and AWS machines.")
if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("baseline");ap.add_argument("candidate");args=ap.parse_args()
    result=compare(load(args.baseline),load(args.candidate))
    save(folder/("comparison-"+args.candidate+".json"),result)
    print(json.dumps({k:v for k,v in result.items() if k not in ("baseline","treatment")},indent=2))

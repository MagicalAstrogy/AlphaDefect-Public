"""Summarize identical live observation windows alongside paired data and gradient checks."""
import json
import math
import statistics
import sys
from pathlib import Path

w=Path(__file__).resolve().parent
sys.path.insert(0,str(w.parent/"ritsu-06161"))
from stage import root,save
out=root/"python/runs/forestcraft_colab/performance_5000"
def read(p):return json.loads(p.read_text())


def summary(label,rows):
    perf=read(out/(label+"-window.json"))
    trace=read(out/(label+"-guards.json"))["events"]
    start=perf["switch"]["version"];window=perf["steady"]
    ends={(e["version"],e["trigger"],e["compile_id"]):e["time"] for e in trace if e["phase"]=="end"}
    def seconds(a,b):
        return sum(ends[(e["version"],e["trigger"],e["compile_id"])]-e["time"] for e in trace
                   if a<=e["version"]<=b and e["phase"]=="start" and e["trigger"]=="DYNAMO" and (e["version"],e["trigger"],e["compile_id"]) in ends)
    times=[rows[v]["t_ppo"] for v in range(start+1,start+39)]
    return dict(steady={k:window[k] for k in ("start_version","end_version","elapsed_s","steps","steps_per_second","gpu_peak_gib")},
                ppo_p50_s=perf["ppo_p50_s"],ppo_p95_s=perf["ppo_p95_s"],ppo_max_s=perf["ppo_max_s"],ppo_s_per_10000=perf["ppo_s_per_10000"],
                learner_wait_pct=perf["learner_wait_pct"],stale_received_pct=perf["stale_received_pct"],
                early_38_recompiles=perf["first_38"]["recompiles"],early_38_dynamo_attempts=perf["first_38"]["dynamo_attempts"],
                early_38_dynamo_seconds=seconds(start,start+38),early_38_effective_per_second=perf["matched_first_38"]["steps_per_second"],
                early_38_ppo_seconds=sum(times),early_38_ppo_p95_s=sorted(times)[math.ceil(.95*len(times))-1],
                steady_recompiles=perf["warmed_compilation"]["recompiles"],steady_dynamo_seconds=seconds(window["start_version"],window["end_version"]),
                logged_limit_events=perf["logged_cache_limit_events"],skipped_updates=perf["skipped_updates"])


if __name__=="__main__":
    stages=[stage for stage in ("control","candidate2","candidate3") if (out/(stage+"-window.json")).exists()]
    keys=("time","t_ppo","version","total_steps")
    rows={}
    with (out.parent/"log.jsonl").open("rb") as f:
        for l in f:
            if l.endswith(b"\n"):
                x=json.loads(l)
                if x["version"]>=1305:rows[x["version"]]={k:x[k] for k in keys}
    result={label:summary(label,rows) for label in stages}
    save(out/"compiler-windows.json",result)
    print(json.dumps(result,indent=2))

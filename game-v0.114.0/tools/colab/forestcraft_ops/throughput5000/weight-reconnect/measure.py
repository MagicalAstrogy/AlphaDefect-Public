"""Compare the GCE donor's real weight formats, timeliness and optimized rows."""
import collections
import json
from pathlib import Path
import statistics
import sys
import time

from gce_client import here,t,c,out,read,record,run
sys.path.insert(0,str(c))
from field import logs_from,bounds,window


def measured(lo,hi,logs):
    result=window(lo,hi,logs)
    a,b=result["start"],result["end"]
    history=run/"collectors/gce-europe-west4/history.jsonl"
    points=[]
    with history.open("rb") as f:
        for line in f:
            if not line.endswith(b"\n"):continue
            d=json.loads(line)
            if a<=d["observed_at"]<=b and d.get("status"):points.append(d)
    weights={s["weights_t"]:s for d in points if (s:=d["status"]).get("weights_t") and a<=s["weights_t"]<=b}
    ranks=result["trial_ranks"]
    assert weights and sum(r["received"] for r in ranks.values())
    result.update(collector_observations=len(points),observed_publications=len(weights),
                  collector_restarts=[points[0]["status"].get("restarts"), points[-1]["status"].get("restarts")],
                  observed_routes=dict(collections.Counter(s.get("weight_route","unknown") for s in weights.values())),
                  observed_codecs=dict(collections.Counter(s.get("weight_codec","unknown") for s in weights.values())),
                  median_wire_bytes=statistics.median(s["weight_wire_bytes"] for s in weights.values()),
                  median_weight_body_s=statistics.median(s["weight_transfer_s"] for s in weights.values()),
                  timely_fraction=1-sum(r["stale"] for r in ranks.values())/sum(r["received"] for r in ranks.values()),
                  observed_collector_cpu=statistics.mean(d["resources"]["cpu_util"] for d in points if "cpu_util" in d.get("resources",{})))
    return result


def main():
    while not (here/"admission.json").exists():
        if read(run/"archetypes_state.json")["mastered"] or (here/"rolled-back.json").exists():return
        time.sleep(12)
    cut=read(here/"cut.json")["version"]
    start=read(here/"admission.json")["at"]
    while not read(run/"archetypes_state.json")["mastered"]:
        logs=logs_from(cut-300)
        try:
            if not (here/"before.json").exists():
                lo,hi=bounds(logs,None,600,end=cut)
                baseline=measured(lo,hi,logs)
                assert baseline["start"]>=read(c/"restored.json")["at"]
                record("before",baseline)
            first=next((v+1 for v in sorted(logs) if logs[v]["time"]>=start+120),None)
            finished=[]
            for k in range(1,4):
                pair=bounds(logs,first,600) if first is not None else None
                if not pair:break
                key=f"after-{k}"
                if not (here/(key+".json")).exists():
                    record(key,measured(*pair,logs))
                finished.append(read(here/(key+".json")))
                first=pair[1]+1
            if len(finished)==3:
                record("field-result",dict(before=read(here/"before.json")["range"],after=[r["range"] for r in finished],
                       gce_sps=[r["trial_used_per_s"] for r in finished],cluster_sps=[r["valid_sps"] for r in finished],
                       timely=[r["timely_fraction"] for r in finished],codecs=[r["observed_codecs"] for r in finished],
                       seconds=sum(r["seconds"] for r in finished),used=sum(r["used"] for r in finished),
                       peak_board_gib=max(r["hardware"]["board_peak_gib"] for r in finished),at=time.time()))
                return
        except (AssertionError,KeyError,TypeError,ValueError) as e:
            print("Awaiting synchronized collector and optimizer records",type(e).__name__,str(e)[:210],flush=True)
        time.sleep(24)


if __name__=="__main__":main()

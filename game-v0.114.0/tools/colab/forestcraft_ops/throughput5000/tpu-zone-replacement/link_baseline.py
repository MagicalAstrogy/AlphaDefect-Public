"""Measure the restored cross-region link on contiguous wall-clock intervals before and after direct serving."""
import importlib
import json
from pathlib import Path
import statistics
import sys
import time
from locate import here,t,read,record,run
sys.path.insert(0,str(t/"checkpoint-io"));import field

def main(standing=False):
    if standing:
        state=Path(read(t.parent/"active-direct-state.json")["directory"])
        grant=read(state/"authorization.json")
        link=min((read(p) for p in state.glob("connection-one-*.json")),key=lambda q:q["cut"])
        assert grant["authorization_reference"]==read(t.parent/"campaign-direct-policy.json")["authorization_reference"]
    else:
        state=t/"direct-after-g4-replacement";link=read(state/"serving.json")
    prefix="standing-" if standing else ""
    cut=link["cut"];first=link["first_ppo"]["version"]
    stamp={x["version"]:x["time"] for x in field.records(run/"log.jsonl") if x["version"]>=cut-1200}
    stop=min(v for v,ts in stamp.items() if ts>=stamp[first]+600)
    start=max(v for v,ts in stamp.items() if ts<=stamp[cut]-600)
    a=field.measure(prefix+"managed-before-direct",start+1,cut,here,record)
    b=field.measure(prefix+"cross-region-direct",first+1,stop,here,record)
    health={}
    for raw in (state/"health.jsonl").open():
        q=json.loads(raw);m=q.get("device",{}).get("status",{})
        if q.get("pair")==link["pair"] and m.get("connected") and m.get("weights_t") and m.get("weight_transfer_s") is not None and b["start"]<=m["weights_t"]<=b["end"]:
            health[m["version"]]=m["weight_transfer_s"]
    def rates(x):
        return dict(rows=x["used"],seconds=x["seconds"],effective_sps=x["valid_sps"],tpu_sps=x["valid_tpu_sps"],
             tpu_stale_fraction=x["contributions"]["TPU"]["stale_fraction"],board_peak_bytes=round(x["hardware"]["board_peak_gib"]*2**30),learner_wait=x["collection_s"]["median"],versions=x["range"])
    details={}
    regions=grant["regions"] if standing else read(t/"g4-replacement/proxy-regions.json")["roles"]
    boot=grant["source_boot"] if standing else read(t/"g4-replacement/g4-started.json")["boot"]
    if standing:
        assert a["learners"][-1]["pid"]==b["learners"][0]["pid"] and link["first_ppo"]["ranks"]["900"][1]>cut
        sys.path.insert(0,str(t/"tpu-v6e1"));audit=importlib.import_module("device-weight-audit")
        for side,window in (("managed",a),("direct",b)):
            obs=audit.measure_interval(side,window["start"],window["end"],*window["range"],{link["device"]["pid"]},probe=audit.m.inspect_direct)
            details[side]=dict(observed=obs["observed"],**obs["medians"])
        end=state/("clean-"+link["pair"]+".json")
        assert not end.is_file() or read(end)["time"]>=b["end"]
    record(prefix+"cross-region-comparison",dict(source_boot=boot,
      tpu_boot=link["device"]["boot"],regions=regions,installs=details,
      through_workstation=rates(a),through_colab=rates(b),median_direct_weight_s=statistics.median(health.values()) if health else None,
      observed_weight_updates=len(health),first_direct_commit=first,rank900_rows=link["first_ppo"]["ranks"]["900"][0],at=time.time()))
if __name__=="__main__":main(standing=sys.argv[1:]==["standing"])

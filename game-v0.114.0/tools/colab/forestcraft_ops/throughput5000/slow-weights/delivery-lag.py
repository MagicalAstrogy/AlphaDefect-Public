"""Align monitored receiver installations with authoritative optimizer publication times."""
import os
import bisect,collections,json,statistics,sys
from pathlib import Path

PROJECT_ROOT = Path(
    os.environ.get("FORESTCRAFT_PROJECT_ROOT") or Path(__file__).resolve().parents[5]
).expanduser().resolve()

r=PROJECT_ROOT / "python/runs/forestcraft_colab";p=r/"performance_5000"
updates=[(x["time"],x["version"]) for l in (r/"log.jsonl").open() if l.endswith("\n") for x in [json.loads(l)]]
times=[x[0] for x in updates]
def at(t):
    i=bisect.bisect_right(times,t)-1
    return updates[i][1] if i>=0 else None
def measure(name):
    w=json.loads((p/"hardware"/(name+".json")).read_text())["window"];a,b=w["first_time"],w["last_time"];hosts={}
    for hist in (r/"collectors").glob("*/history.jsonl"):
        installs={}
        for line in hist.open():
            if not line.endswith("\n"):continue
            x=json.loads(line);s=x.get("status") or {};installed=s.get("weights_t",0);seconds=s.get("weight_transfer_s");ver=s.get("version")
            if ver is None or seconds is None or not a<=installed<=b:continue
            v=at(installed)
            if v is None:continue
            installs[ver]=dict(policy=ver,canonical_at_install=v,lag=v-ver,transfer_s=seconds,wire_MB=s.get("weight_wire_bytes",0)/1e6,
                              version_at_request=at(installed-seconds),time=installed)
        if not installs:continue
        s=list(installs.values());hosts[hist.parent.name]=dict(observed_installs=len(s),median_lag_versions=statistics.median(x["lag"] for x in s),
              median_request_to_install_s=statistics.median(x["transfer_s"] for x in s),median_wire_MB=statistics.median(x["wire_MB"] for x in s),
              p90_lag=sorted(x["lag"] for x in s)[int(.9*(len(s)-1))],already_past_policy_at_request=statistics.median(max(0,x["version_at_request"]-x["policy"]) for x in s),samples=s)
    return dict(seconds=w["elapsed_s"],stale_fraction=w["stale_received_fraction"],hosts=hosts)
labels=["t4-before","t4-added","t4-replacement"]
rows={name:measure(name) for name in labels if (p/"hardware"/(name+".json")).is_file()}
destination=p/"weight-slow-clients/weight-delivery-lag.json"
destination.write_text(json.dumps(rows,indent=2)+"\n")
for k,v in rows.items():
    print(k,{n:(s["median_lag_versions"],s["p90_lag"],s["median_request_to_install_s"],s["already_past_policy_at_request"]) for n,s in v["hosts"].items()})

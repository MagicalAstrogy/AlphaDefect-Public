"""Relate lag rejections on the faster G4 to actual collector weight installs and PPO use."""
import bisect,json,statistics,sys
from pathlib import Path
from controller import out,read,root,save
r=root/"python/runs/forestcraft_colab"
two=len(sys.argv)>1 and sys.argv[1]=="two"
base=read(out.parent/"tpu-v6e1/two-core-before.json") if two else read(out/"canonical-throughput.json")
start,end=base["versions"];rows=[]
with (r/"log.jsonl").open("rb") as f:
 for raw in f:
  if raw.endswith(b"\n"):
   v=json.loads(raw)
   if start-30<=v["version"]<=end:rows.append(v)
times=[v["time"] for v in rows];versions=[v["version"] for v in rows]
result={};rows_in=[q for q in rows if q["version"]>=start];first=next(v["time"] for v in rows if v["version"]==start-1)
for who,ranks in (("gce-singapore",["500","501","502"]),("aws-singapore",["600","601"])):
 raw=sum(q["rank_lag"].get(k,[0,0,0])[0] for k in ranks for q in rows_in);stale=sum(q["rank_lag"].get(k,[0,0,0])[1] for k in ranks for q in rows_in)
 age=sum(q["rank_lag"].get(k,[0,0,0])[0]*q["rank_lag"].get(k,[0,0,0])[2] for k in ranks for q in rows_in)/raw
 versions_={};snapshots=[]
 p=r/"collectors"/who/"history.jsonl"
 with p.open() as f:
  for line in f:
   if not line.endswith("\n"):continue
   doc=json.loads(line);state=doc.get("status") or {};t=state.get("weights_t",0)
   if first<=t<=times[-1] and state.get("version") and state.get("weight_transfer_s") is not None:
    versions_[state["version"]]=(state["weight_transfer_s"],versions[bisect.bisect_right(times,t)-1]-state["version"],state.get("weight_route"),state.get("weights_err",""))
 vals=list(versions_.values())
 result[who]=dict(received=raw,rejected_over_lag=stale,rejected_fraction=stale/raw,native_used=sum(base["rank_rows"][k] for k in ranks),
   used_sps=sum(base["rank_rows"][k] for k in ranks)/base["wall_seconds"],mean_send_to_learner_s=age,sampled_weight_installs=len(vals),
   median_transfer_s=statistics.median(v[0] for v in vals) if vals else None,
   median_policy_lag_at_local_install=statistics.median(v[1] for v in vals) if vals else None,
   routes=sorted({v[2] for v in vals}),reports_with_refused_preferred_route=sum("Connection refused" in v[3] for v in vals))
proof=dict(version_range=[start,end],wall_seconds=base["wall_seconds"],sources=result)
save(out/("donor-freshness-two-cores.json" if two else "donor-freshness.json"),proof);print(json.dumps(proof,indent=2))

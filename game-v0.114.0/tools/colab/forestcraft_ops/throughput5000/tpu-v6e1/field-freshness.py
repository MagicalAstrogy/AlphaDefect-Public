"""Explain loss of freshness using optimizer rejections, actual embedded transmission times and observed installs."""
import bisect,collections,importlib,json,statistics,sys,time
m=importlib.import_module("tpu-control");run=m.root/"python/runs/forestcraft_colab"
def audit(name,label):
 doc=m.read(m.report/name);lo,hi=doc["versions"]
 rows={}
 with (run/"log.jsonl").open("rb") as f:
  for raw in f:
   if raw.endswith(b"\n"):
    r=json.loads(raw)
    if lo-45<=r["version"]<=hi:rows[r["version"]]=(r["time"],r.get("rank_lag",{}))
 versions=sorted(rows);ts=[rows[v][0] for v in versions];a,b=rows[lo-1][0],rows[hi][0]
 out={}
 for who,ranks in ((m.name,["900"]),("gce-singapore",["500","501","502"]),("aws-singapore",["600","601"])):
  elems=[rows[v][1].get(k,[0,0,0]) for v in range(lo,hi+1) for k in ranks];received=sum(s[0] for s in elems)
  if not received:continue
  stale=sum(s[1] for s in elems);age=sum(s[0]*s[2] for s in elems)/received
  snapshots={}
  with (run/"collectors"/who/"history.jsonl").open() as stream:
   for line in stream:
    if not line.endswith("\n"):continue
    obj=json.loads(line).get("status") or {};vt=obj.get("weights_t",0);v=obj.get("version");tx=obj.get("weight_transfer_s")
    if v is None or tx is None or not a<=vt<=b:continue
    current=versions[bisect.bisect_right(ts,vt)-1];requested=versions[bisect.bisect_right(ts,vt-tx)-1]
    snapshots[v]=dict(install_lag=current-v,before_transfer_lag=requested-v,body_s=tx,wire_mb=obj.get("weight_wire_bytes",0)/1e6)
  out[who]=dict(received=received,stale=stale,fraction=stale/received,accepted=sum(doc["rank_rows"].get(k,0) for k in ranks),
              send_to_learner_s=age,observed_installs=len(snapshots),**{key:statistics.median([s[key] for s in snapshots.values()]) if snapshots else None
              for key in ("install_lag","before_transfer_lag","body_s","wire_mb")})
 out=dict(versions=[lo,hi],measured_wall=doc["wall_seconds"],sources=out,at=time.time())
 m.record(label+"-freshness",out);print(json.dumps(out,indent=2))
if __name__=="__main__":audit(*sys.argv[1:])

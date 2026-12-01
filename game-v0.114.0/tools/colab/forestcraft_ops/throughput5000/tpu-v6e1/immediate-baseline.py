"""Audit the last complete ten minutes of the same G4 learner immediately before the TPU collector launch."""
import collections,importlib,json,statistics,subprocess,time
from pathlib import Path
m=importlib.import_module("tpu-control")
run=m.root/"python/runs/forestcraft_colab"
end=m.read(m.w/"shape.json")["baseline_version"];rows={}
with (run/"log.jsonl").open("rb") as f:
 for line in f:
  if line.endswith(b"\n"):
   x=json.loads(line)
   if end-500<=x["version"]<=end:rows[x["version"]]=(x["time"],x["total_steps"],x["t_ppo"])
t=rows[end][0];anchor=max(v for v,row in rows.items() if row[0]<=t-600)
g=m.native(anchor+1,node=m.leader);assert g["pid"]==m.current_learner()["pid"]
actual=[r for r in g["records"] if r["version"]<=end];assert [r["version"] for r in actual]==list(range(anchor+1,end+1))
valid=collections.Counter();partial=[]
for r in actual:
 assert r["steps"]==rows[r["version"]][1] and sum(s[0] for s in r["ranks"].values())==r["rows"]
 if r["epochs"]>0 and r["skipped"]==0:
  valid.update({k:s[0] for k,s in r["ranks"].items()})
 else:partial.append(r["version"])
expected={str(v) for v in (*range(8),500,501,502,600,601)}
assert {k for k,v in valid.items() if v}==expected
raw=json.loads(subprocess.check_output(["python3",str(m.c/"capacity.py"),str(anchor+1),str(end)]))
wall=t-rows[anchor][0];total=sum(valid.values());rate=total/wall;s=raw
assert wall>=600 and raw["steps"]==rows[end][1]-rows[anchor][1] and total<=raw["steps"]
unit=m.read(m.g4report/"allocation.json")["marginal_cu_h"]
doc=dict(wall_seconds=wall,versions=[anchor+1,end],first_time=rows[anchor][0],end_time=t,valid_rows=total,valid_sps=rate,rank_rows=dict(valid),head_advance=raw["steps"],skipped_updates=partial,
 g4_local_sps=sum(valid[str(i)] for i in range(8))/wall,gce_aws_sps=sum(valid[str(i)] for i in (500,501,502,600,601))/wall,
 g4_gpu=raw["mean_gpu"],g4_cpu=raw["primary_cpu"],g4_ppo_p50=raw["ppo_median_s"],stale_fraction=raw["stale_received_fraction"],learner_pid=g["pid"],
 active_training_cu_h=unit,training_cu_per_million=unit*1e6/(3600*rate),billed_setup_cu_h=m.read(m.w/"allocation.json")["cu_per_hour"],at=time.time())
m.record("two-core-immediately-before",doc);print(rate,wall,dict(valid),flush=True)

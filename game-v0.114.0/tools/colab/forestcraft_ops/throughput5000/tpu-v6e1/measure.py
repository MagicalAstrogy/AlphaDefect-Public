"""Measure a full two-core G4 production window with or without confirmed TPU-origin PPO rows."""
import argparse
import json
import math
import statistics
import subprocess
import sys
import time
from pathlib import Path
w=Path(__file__).resolve().parent;t=w.parent
sys.path[:0]=[str(t/"g4-consolidation"),str(t/"hardware")]
from controller import c,out as g4,root,save,name
from window import analyze,native
run=root/"python/runs/forestcraft_colab"
out=run/"performance_5000/tpu-v6e1"
def read(p):return json.loads(p.read_text())
def process(mode):
 before=mode in ("before","routed","bounded")
 label={"before":"g4-two-cores-before-tpu","routed":"g4-two-cores-gce-canonical-relay","bounded":"g4-two-cores-bounded-simulators","after":"g4-two-cores-with-tpu","adaptive":"g4-two-cores-with-240-tpu","stream240":"g4-240-tpu-streamed-weights","packed240":"g4-240-tpu-trajectory-zlib6","gce240":"g4-240-tpu-gce-own-weights","official240":"g4-240-tpu-official-single-session","pipeline240":"g4-240-tpu-early-batch-dispatch","compiled240":"g4-240-tpu-compiled-policy"}[mode]
 retired=["100","101","300","301","700","701"]+ (["900"] if before else [])
 cut=read(g4/"two-core-placement.json")["starting_version"] if before else read(w/"shape.json")["baseline_version"]
 ranks=[] if before else ["900"]
 if mode=="adaptive":cut=read(w/"adaptive-shape.json")["baseline_version"]
 if mode=="stream240":cut=read(w/"stream-selection.json")["baseline_version"]
 if mode=="packed240":cut=read(w/"packed-selection.json")["baseline_version"]
 if mode=="gce240":
  cut=read(w/"gce-own-activation.json")["cutoff"];ranks=["900","500","501","502"]
 if mode=="compiled240":
  cut=read(w/"compiled-plan.json")["baseline_version"];ranks=["900","500","501","502"]
 if mode=="pipeline240":
  cut=read(w/"pipeline-plan.json")["baseline_version"];ranks=["900","500","501","502"]
 if mode=="official240":
  cut=read(w/"official-cutoff.json")["version"];ranks=["900","500","501","502"]
 if mode=="bounded":
  cut=read(g4/"bounded-engine-start.json")["version"]
 if mode=="routed":
  cut=read(g4/"gce-current-weight-route.json")["cutoff"]
  ranks=["500","501","502"]
 while True:
  try:phase=analyze(label,ranks,cut,600,retired)
  except (RuntimeError,ValueError,OSError,subprocess.SubprocessError) as e:
   print("Waiting for complete trainer logs",type(e).__name__,flush=True);time.sleep(13);continue
  print(phase,flush=True)
  if phase.startswith("COMPLETE"):break
  time.sleep(14)
 data=read(out.parent/"hardware"/(label+".json"));stat=data["window"];ranks_used=data["confirmed_ppo_by_rank"]
 records=native(stat["start_version"],node=name)["records"]
 records=[r for r in records if r["version"]<=stat["end_version"]]
 assert records and len(records)==stat["end_version"]-stat["start_version"]+1
 assert all(sum(v[0] for v in r["ranks"].values())==r["rows"] for r in records)
 must=[str(k) for k in range(8)]+["500","501","502","600","601"]+ranks
 assert all(ranks_used.get(k,0)>0 for k in must) and not any(ranks_used.get(k) for k in retired)
 wall=stat["last_time"]-stat["first_time"];total=sum(ranks_used.values())
 assert wall>=600 and total<=stat["steps"] and all(min(v[1] for r in records for k,v in r["ranks"].items() if k==rank)>cut for rank in must)
 train=[];boards=[]
 with (run/"log.jsonl").open("rb") as f:
  for raw in f:
   if not raw.endswith(b"\n"):continue
   row=json.loads(raw)
   if stat["start_version"]<=row["version"]<=stat["end_version"]:train.append(row["t_ppo"])
 assert len(train)==len(records)
 with (run/"gpu_window.jsonl").open("r") as f:
  for raw in f:
   if not raw.endswith("\n"):continue
   row=json.loads(raw)
   if row["start"]>=stat["first_time"] and row["end"]<=stat["last_time"] and "peak_learner_gpu_bytes" in row:boards.append(row)
 assert boards
 cu=float(read(g4/"allocation.json")["marginal_cu_h"])
 if not before:cu+=float(read(w/"allocation.json")["cu_per_hour"])
 speed=total/wall
 report=dict(label=label,wall_seconds=wall,versions=[stat["start_version"],stat["end_version"]],head_advance=stat["steps"],valid_rows=total,
             valid_sps=speed,skipped_updates=data["unconfirmed_partial_updates"],rank_rows=ranks_used,tpu_sps=ranks_used.get("900",0)/wall,
             g4_local_sps=sum(ranks_used[str(k)] for k in range(8))/wall,stale_fraction=stat["stale_received_fraction"],
             g4_cpu=stat["primary_cpu"],g4_gpu=stat["mean_gpu"],learner_ppo_median=statistics.median(train),
             learner_ppo_p95=sorted(train)[math.ceil(.95*len(train))-1],g4_collection_share=stat["collect_wall_share"],g4_ppo_share=stat["ppo_wall_share"],
             learner_gpu_peak_gib=max(q["peak_learner_gpu_bytes"] for q in boards)/2**30,board_gpu_peak_gib=max(q["peak_mib"] for q in boards)/1024,
             min_available_gib=min(q["min_available_gib"] for q in boards),colab_cu_h=cu,cu_per_million=cu*1e6/(3600*speed),
             selected_cores=2,windows_rows=data["windows_4090_rows"],at=time.time())
 if not before:
  comparator=next(out/n for n in ("two-core-bounded.json","two-core-routed.json","two-core-before.json") if (out/n).is_file())
  previous=read(comparator);report.update(reference=comparator.name,net_sps_gain=speed-previous["valid_sps"],cu_ratio=report["cu_per_million"]/previous["cu_per_million"])
 if mode=="adaptive":
  fixed=read(out/"two-core-after.json");report.update(fixed_tpu_sps_gain=speed-fixed["valid_sps"],tpu_fixed_rank_gain=report["tpu_sps"]-fixed["tpu_sps"])
 if mode=="stream240":
  cached=read(out/"two-core-adaptive.json");report.update(cache_240_net_gain=speed-cached["valid_sps"],cache_240_rank_gain=report["tpu_sps"]-cached["tpu_sps"])
 if mode=="packed240":
  previous=read(out/read(w/"packed-selection.json")["reference"]);report.update(raw_240_net_gain=speed-previous["valid_sps"],raw_240_rank_gain=report["tpu_sps"]-previous["tpu_sps"])
 if mode=="gce240":
  previous=read(out/"two-core-packed240.json")
  report.update(previous_group_sps=previous["valid_sps"],previous_tpu_sps=previous["tpu_sps"],
                gce_sps=sum(ranks_used[k] for k in ("500","501","502"))/wall,group_gain=speed-previous["valid_sps"])
 if mode in ("official240","pipeline240"):
  previous=read(out/"two-core-gce240.json");report.update(previous_group_sps=previous["valid_sps"],previous_tpu_sps=previous["tpu_sps"],group_gain=speed-previous["valid_sps"],rank_gain=report["tpu_sps"]-previous["tpu_sps"])
 if mode=="compiled240":
  previous=read(out/read(w/"compiled-plan.json")["reference"]);report.update(previous_group_sps=previous["valid_sps"],previous_tpu_sps=previous["tpu_sps"],group_gain=speed-previous["valid_sps"],rank_gain=report["tpu_sps"]-previous["tpu_sps"])
 save(out/("two-core-"+mode+".json"),report)
 print("Certified committed rate",speed,"TPU rows",ranks_used.get("900",0),flush=True)
if __name__=="__main__":process(sys.argv[1])

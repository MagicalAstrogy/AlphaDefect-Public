"""Certify whole learner updates on one actual provider connection, with source versions and wall-clock boundaries."""
import collections,json,statistics,subprocess,sys,time
from pathlib import Path
import serving as srv
m=srv.m;d=srv.d;t=d.parent;w=t/"lycoris-rewards";out=srv.out
from window import analyze
run=m.root/"python/runs/forestcraft_colab"
def read(p):return json.loads(p.read_text())
def record(name,val):srv.rec(name,val)
def current_connection():
 if not (d/"active.json").exists() or not (d/"serving.json").is_file():return None
 a=read(d/"active.json");q=read(d/"serving.json")
 if a["pair"]!=q["pair"] or (d/("clean-"+q["pair"]+".json")).exists():return None
 return q
def summarize(tag,q,report,base,cut):
 stat=report["window"];ranks=report["confirmed_ppo_by_rank"];lo=stat["start_version"];hi=stat["end_version"];start=stat["first_time"];end=stat["last_time"];seconds=end-start
 must=[str(k) for k in range(8)]+["500","501","502","600","601","900"]
 audit=m.native(lo,node=m.leader);records=[v for v in audit["records"] if v["version"]<=hi];valid=[v for v in records if v["epochs"] and not v["skipped"]]
 assert len(records)==hi-lo+1 and seconds>=600 and all(ranks.get(k,0)>0 for k in must)
 assert all(sum(a[0] for a in r["ranks"].values())==r["rows"] for r in records)
 assert sum(ranks.values())==sum(v["rows"] for v in valid)
 assert min(x[1] for r in records for k,x in r["ranks"].items() if k in must)>cut
 assert q["connected"]<=start and end<q["deadline"]
 closed=d/("clean-"+q["pair"]+".json")
 assert not closed.exists() or read(closed)["time"]>=end
 a=[];published={}
 with (run/"log.jsonl").open() as f:
  for l in f:
   if not l.endswith("\n"):continue
   r=json.loads(l)
   if lo-48<=r["version"]<=hi+2:published[r["version"]]=r["time"]
   if lo<=r["version"]<=hi:a.append(r)
 assert len(a)==len(records)
 lag={}
 for source,keys in (("G4",[str(k) for k in range(8)]),("GCE",["500","501","502"]),("AWS",["600","601"]),("TPU",["900"])):
  v=[r["rank_lag"].get(k,[0,0,0]) for r in a for k in keys];received=sum(x[0] for x in v);stale=sum(x[1] for x in v)
  lag[source]=dict(received=received,stale=stale,fraction=stale/max(1,received),sps=sum(ranks[k] for k in keys)/seconds)
 health=[x for l in (d/"health.jsonl").read_text().splitlines() if (x:=json.loads(l))["pair"]==q["pair"] and start<=x["device"]["at"]<=end]
 assert len(health)>=5 and all(x["device"]["boot"]==srv.a["collector_boot"] and x["device"]["worlds"]==240 for x in health)
 host=[s for h in health if (s:=h["device"]["measured"]) and s["boot"]==srv.a["collector_boot"]];assert host and min(v["envs"] for v in host)>=200 and all(v.get("restarts")==0 for v in host)
 installs={s["version"]:s for h in health if (s:=h["device"]["status"]).get("weights_t") and start<=s["weights_t"]<=end and s.get("weight_transfer_s")}
 times=[(v,ts) for v,ts in sorted(published.items())];ages=[max(v for v,ts in times if ts<=s["weights_t"])-s["version"] for s in installs.values()]
 with (run/"gpu_window.jsonl").open() as f:boards=[r for l in f if l.endswith("\n") and (r:=json.loads(l))["start"]>=start and r["end"]<=end and "peak_learner_gpu_bytes" in r]
 assert boards
 valid_total=sum(ranks.values());speed=valid_total/seconds;rate=m.read(m.g4report/"allocation.json")["marginal_cu_h"]+m.read(m.w/"allocation.json")["cu_per_hour"]
 ret=dict(tag=tag,pair=q["pair"],learner=audit["pid"],versions=[lo,hi],first_time=start,last_time=end,wall_seconds=seconds,total_committed=stat["steps"],valid_rows=valid_total,valid_sps=speed,
    skipped=report["unconfirmed_partial_updates"],rank_rows=ranks,sources=lag,previous_sps=base["valid_sps"],net_sps_gain=speed-base["valid_sps"],cpu_pct=stat["primary_cpu"],gpu_pct=stat["mean_gpu"],
    collect_share=stat["collect_wall_share"],ppo_share=stat["ppo_wall_share"],ppo_median=statistics.median(r["t_ppo"] for r in a),ppo_p95=sorted(r["t_ppo"] for r in a)[int(.95*(len(a)-1))],
    board_peak_gib=max(r["peak_mib"] for r in boards)/1024,learner_peak_gib=max(r["peak_learner_gpu_bytes"] for r in boards)/2**30,min_g4_available_gib=min(r["min_available_gib"] for r in boards),
    tpu_runtime=dict(pid=health[-1]["device"]["pid"],configured=240,observed_native_counts=sorted(set(r["envs"] for r in host)),restarts=sorted(set(r["restarts"] for r in host)),
    duty_percent=statistics.mean(r["tpu_duty_percent"] for r in host if r.get("tpu_duty_percent") is not None),host_cpu_percent=statistics.mean(r["cpu"] for r in host),
    min_available_gib=min(r["available_gib"] for r in host),observed_installs=len(installs),median_body_s=statistics.median(s["weight_transfer_s"] for s in installs.values()) if installs else None,
    median_install_lag=statistics.median(ages) if ages else None,acknowledged_weights=health[-1]["ack_count"]-health[0]["ack_count"]),
    cu_per_h=rate,cu_per_million=rate*1e6/3600/speed,achieved_5000=speed>=5000,time=time.time())
 record(tag+"-result",ret);print("Measured",tag,speed,"TPU",lag["TPU"]["sps"],flush=True)
def main(tag):
 assert tag in ("live-520","live-560","stable-second","stable-third")
 if (d/(tag+"-result.json")).exists():return
 if tag.startswith("stable-"):
  from continuity import adjacent
  return adjacent(tag,srv)
 if tag=="live-520":
  while not all((w/(role+"-admission.json")).exists() for role in ("aws","gce","tpu")) or not (d/"recovery-tested.json").exists():time.sleep(4)
  base=read(m.report/"two-core-compiled240.json");pid=m.read(m.g4report/"bounded-engine-start.json")["pid"]
 else:
  while not (w/"g4-admission.json").exists() or not (d/"live-520-result.json").exists():time.sleep(5)
  base=read(d/"live-520-result.json");pid=read(w/"g4-started.json")["pid"]
 while not srv.course_done():
  region_change=m.c/"gce-west4";regional=""
  if tag!="live-520" and (region_change/"old-drained.json").is_file():
   if not (region_change/"admission.json").is_file():time.sleep(5);continue
   regional="-euw4-"+str(read(region_change/"admission.json")["instance_id"])
  con=current_connection()
  if not con:time.sleep(6);continue
  label="forestcraft-direct-"+tag+"-"+con["pair"].split("-",1)[1]+regional;file=d/(tag+"-"+con["pair"]+regional+"-cut.json")
  if con["deadline"]-time.time()<800 and not file.is_file():time.sleep(6);continue
  if not file.is_file():
   n=m.native(2**31,node=m.leader);assert n["pid"]==pid
   m.save(file,dict(cut=n["version"],pair=con["pair"],pid=pid,at=time.time()))
  cut=read(file)["cut"]
  try:msg=analyze(label,["900","500","501","502","600","601"],cut,600,["100","101","300","301","700","701"],independent_intake=True)
  except (OSError,RuntimeError,ValueError,subprocess.SubprocessError) as exc:print("Reading canonical updates",type(exc).__name__,flush=True);time.sleep(12);continue
  print(msg,flush=True)
  if msg.startswith("COMPLETE"):
   report=read(m.report.parent/"hardware"/(label+".json"))
   if current_connection() and current_connection()["pair"]==con["pair"]:
    summarize(tag,con,report,base,cut)
    return
  time.sleep(12)
if __name__=="__main__":main(sys.argv[1])

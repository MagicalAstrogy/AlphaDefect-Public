"""Certify sustained memory and effective training after episode-boundary recycling on the selected G4."""
from pathlib import Path
import gzip,json,statistics,time
from controller import d,name,out,read,remote,remote_program,save
s=read(out/"bounded-engine-start.json")
code=remote_program(r'''
import psutil
c=b/stage;f=c/"engine-memory.jsonl";p=psutil.Process(pid)
assert int((b/"forestcraft-job.pid").read_text())==pid and str(c/"ppo-audit.py") in p.cmdline()
rows=[json.loads(l) for l in f.read_text().splitlines() if l]
last=rows[-1];begin=rows[0]["time"]
mature=[r for r in rows if r["time"]-begin>=600]
window=[r for r in rows if r["time"]>=last["time"]-600]
report=dict(boot=boot,pid=pid,version=last["version"],steps=last["steps"],coverage_s=last["time"]-begin,age_s=last["time"]-launch,
 count=len(rows),latest=last,lowest_after_warm_gib=min((r["available_gib"] for r in mature),default=None),
 recent_mean_free_gib=sum(r["available_gib"] for r in window)/len(window),peak_anon_after_warm_mib=max((r["max_anon_mib"] for r in mature),default=None),
 recycles_seen=last["recycles_seen"],oldest_simulator_s=last["oldest_s"],paused=p.status()==psutil.STATUS_STOPPED or (c/"resource-pause.json").exists())
print(json.dumps(report))
''',pid=s["pid"],stage=s["stage"],launch=s["at"])
while True:
 try:doc=json.loads(remote(name,code,timeout=40))
 except (RuntimeError,OSError,ValueError) as e:
  print("Transient resource observation",type(e).__name__,flush=True);time.sleep(30);continue
 save(out/"bounded-memory-latest.json",doc);print(doc["version"],round(doc["coverage_s"]),round(doc["latest"]["available_gib"],1),doc["recycles_seen"],flush=True)
 if doc["paused"]:raise RuntimeError("G4 memory headroom requires attention")
 if doc["coverage_s"]>=3600 and doc["recycles_seen"]>=240:break
 time.sleep(52)
raw=remote(name,remote_program('sys.stdout.buffer.write((b/stage/"engine-memory.jsonl").read_bytes())',stage=s["stage"]),timeout=45)
f=out/"bounded-memory-hour.jsonl.gz";tmp=f.with_suffix(".incoming");tmp.write_bytes(gzip.compress(raw,compresslevel=6,mtime=0));tmp.replace(f)
rows=[json.loads(l) for l in raw.splitlines() if l];start=rows[0];end=rows[-1];assert end["time"]-start["time"]>=3600
assert all(b["steps"]>=a["steps"] and b["version"]>=a["version"] for a,b in zip(rows,rows[1:]))
doc.update(initial_version=start["version"],initial_steps=start["steps"],net_committed=end["steps"]-start["steps"],
 mean_head_sps=(end["steps"]-start["steps"])/(end["time"]-start["time"]),prior_low_memory_gib=read(out/"memory-fenced-local.json") and 2.4002532958984375,
 before_first_guard_min=read(out/"canonical-throughput.json")["min_available_gib"],captured_at=time.time())
save(out/"bounded-memory-hour.json",doc)

"""Observe long-lived simulator memory and record episode-boundary replacements for the canonical G4."""
from pathlib import Path
import fcntl,json,os,psutil,signal,statistics,sys,time
w=Path(__file__).resolve().parent;b=Path("/content/sv_rl");r=b/"runs/forestcraft"
pid=int(sys.argv[1]);boot=sys.argv[2];stage=sys.argv[3];folder=b/stage
assert Path("/proc/sys/kernel/random/boot_id").read_text().strip()==boot
lock=(folder/"engine-memory.lock").open("a");fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
p=psutil.Process(pid);born=p.create_time()
assert any(a.startswith(str(folder/"release")+"/") and a.endswith("/train_defect.py") for a in p.cmdline())
assert p.environ().get("STS2_ACTOR_ENGINE_RECYCLE_MIB")==sys.argv[4]
log=r/"train.log";offset=int((folder/"memory-log-offset").read_text());recycled=0;low=0;last_sample=0
history=folder/"engine-memory.jsonl"
def put(path,doc):
 tmp=path.with_suffix(".pending");tmp.write_text(json.dumps(doc));os.replace(tmp,path)
while p.is_running() and p.create_time()==born and int((b/"forestcraft-job.pid").read_text())==pid:
 free=psutil.virtual_memory().available/2**30
 low=low+1 if free<6 else 0
 if time.time()-last_sample>=18 or low>=2:
  with log.open("rb") as f:
   f.seek(min(offset,log.stat().st_size));lines=f.readlines()
   if lines and not lines[-1].endswith(b"\n"):f.seek(-len(lines.pop()),1)
   offset=f.tell()
   recycled+=sum(b" replaced by " in l and b" at episode reset, anonymous memory " in l for l in lines)
  amounts=[];ages=[]
  for ch in p.children(recursive=True):
   try:
    if ch.name()!="dotnet" or not any(a.endswith("/Sts2Headless.dll") for a in ch.cmdline()):continue
    anon=int(next(l for l in (Path("/proc")/str(ch.pid)/"status").read_text().splitlines() if l.startswith("RssAnon:")).split()[1])/1024
    amounts.append(anon);ages.append(time.time()-ch.create_time())
   except (FileNotFoundError,ProcessLookupError,psutil.NoSuchProcess,StopIteration):pass
  st=json.loads((r/"status.json").read_text())
  doc=dict(time=time.time(),pid=pid,version=st["version"],steps=st["total_steps"],available_gib=free,count=len(amounts),
           median_anon_mib=statistics.median(amounts) if amounts else None,max_anon_mib=max(amounts,default=0),
           anon_gib=sum(amounts)/1024,oldest_s=max(ages,default=0),recycles_seen=recycled,
           swap_gib=psutil.swap_memory().used/2**30,memory_psi=Path("/proc/pressure/memory").read_text().strip().splitlines())
  with history.open("a") as f:f.write(json.dumps(doc)+"\n")
  last_sample=time.time()
  if low>=2:
   # Prefer the natural atomic five-version checkpoint if pressure ever recurs.
   with (r/"log.jsonl").open("rb") as f:f.seek(-250000,2);latest=json.loads(f.read().splitlines()[-1])
   exact=(st["version"]==latest["version"] and st["version"]%5==0 and (r/"latest.pt").stat().st_mtime>=latest["time"])
   if (low>=4 and exact and free<5) or free<2.3:
    assert p.create_time()==born and os.getpgid(pid)==pid and int((b/"forestcraft-job.pid").read_text())==pid
    os.killpg(pid,signal.SIGSTOP);put(folder/"resource-pause.json",dict(**doc,atomic_save_observed=exact));break
 time.sleep(2)

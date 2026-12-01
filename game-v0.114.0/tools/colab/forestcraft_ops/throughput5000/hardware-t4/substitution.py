"""Measure a real GPU-for-CPU substitution while keeping the incumbent recoverable."""
import importlib.util
import json
import os
import subprocess
import sys
import time
from pathlib import Path

d=Path(__file__).resolve().parent;t=d.parent;c=t.parent
sys.path[:0]=[str(t/"hardware"),str(c/"ritsu-06161")]
from stage import remote,root,save
from window import read,native,analyze
from provider import inventory
run=root/"python/runs/forestcraft_colab";perf=run/"performance_5000";out=perf/"collector-t4";hw=perf/"hardware"
def read_if(p):
    return read(p) if p.is_file() else None
def operate(phase):
    intent=read(out/"substitution-intent.json");node=intent["incumbent"]
    owner=read(c/"campaign-ownership.json")
    s='''
import fcntl,json,os,signal,subprocess,sys,time
from pathlib import Path
import psutil
b=Path("/content/sv_rl");w=b/"throughput5000/t4-substitution";w.mkdir(exist_ok=True,parents=True)
assert Path("/proc/sys/kernel/random/boot_id").read_text().strip()==boot and (b/".forestcraft-campaign-id").read_text().strip()==tag
pid=int((b/"collector.pid").read_text());parent=psutil.Process(pid)
assert any(k.endswith("/remote_actors.py") for k in parent.cmdline()) and parent.cmdline()[parent.cmdline().index("--rank0")+1]==rank
lock=(w/"switch.lock").open("a");fcntl.flock(lock,fcntl.LOCK_EX)
def save(p,x):
 tmp=p.with_suffix(".next");tmp.write_text(json.dumps(x));os.replace(tmp,p)
rec=w/"paused.json";restored=w/"resumed.json"
if phase=="pause":
 if rec.is_file():
  assert not restored.is_file();print(rec.read_text());sys.exit()
 procs=[parent,*parent.children(recursive=True)]
 assert sum(x.name()=="dotnet" for x in procs)==20 and os.getpgid(pid)==pid
 ids={str(q.pid):q.create_time() for q in procs}
 # The watchdog owns a different session and can resume only these same process identities.
 restore="""import json,os,signal,sys,time
from pathlib import Path
import psutil
w=Path(__file__).resolve().parent; time.sleep(26*60)
if (w/'permanent.json').is_file() or (w/'resumed.json').is_file():sys.exit()
r=json.loads((w/'paused.json').read_text())
for k,t in reversed(list(r['pids'].items())):
 try:
  p=psutil.Process(int(k))
  if p.create_time()==t:p.send_signal(signal.SIGCONT)
 except psutil.NoSuchProcess:pass
(w/'auto-resumed.json').write_text(str(time.time()))
"""
 (w/"restore.py").write_text(restore)
 g=subprocess.Popen([sys.executable,"-I",str(w/"restore.py")],start_new_session=True,stdin=subprocess.DEVNULL,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
 r=dict(pid=pid,pids=ids,watchdog=g.pid,boot=boot,at=time.time());save(rec,r)
 try:
  for q in procs:q.suspend()
  time.sleep(.4)
  assert all(q.status() in (psutil.STATUS_STOPPED,psutil.STATUS_TRACING_STOP) for q in procs)
 except BaseException:
  for q in reversed(procs):
   try:q.resume()
   except psutil.NoSuchProcess:pass
  save(restored,dict(at=time.time(),incomplete=True));raise
 print(json.dumps(r))
elif phase=="resume":
 prior=json.loads(rec.read_text());assert prior["pid"]==pid
 for k,born in reversed(list(prior["pids"].items())):
  try:
   q=psutil.Process(int(k))
   if q.create_time()==born:q.resume()
  except psutil.NoSuchProcess:pass
 time.sleep(.3);assert parent.status()!=psutil.STATUS_STOPPED
 r=dict(pid=pid,boot=boot,at=time.time(),saved_processes=len(prior["pids"]));save(restored,r);print(json.dumps(r))
else:raise ValueError(phase)
'''
    args=dict(tag=owner["tag"],boot=owner["colab"][node]["boot"],phase=phase,rank=intent["old_ranks"][0])
    return json.loads(remote(node,"\n".join(f"{k}={v!r}" for k,v in args.items())+"\n"+s,timeout=40))
def run_trial():
    while not (out/"mainline-comparison.json").is_file():
        if (out/"candidate-release.json").exists():return
        time.sleep(12)
    comparison=read(out/"mainline-comparison.json");a=comparison["before"];b=comparison["after"]
    # If the extra fan-out increased staleness, the added-node arm cannot answer the replacement question.
    if b["stale_received_fraction"]<=a["stale_received_fraction"]+.02 and comparison["added_effective_steps_per_hour"]>0:
        print("Added-node result is already available without a material weight-lag increase.",flush=True);return
    ranks=read(hw/"t4-before.json")["confirmed_ppo_by_rank"]
    old=min((100,300),key=lambda k:sum(ranks[str(i)] for i in (k,k+1)))
    node={100:"sv-elf-cpu",300:"sv-elf-cpu3"}[old]
    intent=dict(incumbent=node,old_ranks=[str(old),str(old+1)],new_ranks=comparison["new_ranks"],reason="Measure the requested replacement with the original count of active weight consumers.",time=time.time())
    save(out/"substitution-intent.json",intent)
    # Both machines have already supplied real optimizer rows. Bound the remaining comparison to the current account.
    subprocess.run(["systemd-run","--user","--unit=forestcraft-t4-replacement-expiry","--on-active=27m","--setenv=FORESTCRAFT_TRIAL_GPU=T4",
                    sys.executable,str(t/"hardware-g4/study.py"),"expire"],check=True)
    subprocess.run(["systemctl","--user","stop","forestcraft-t4-field-expiry.timer"],check=True)
    paused=operate("pause");save(out/"incumbent-paused.json",paused)
    try:
        print("Paused the serving CPU collector reversibly",node,paused["pid"],flush=True)
        deadline=time.monotonic()+420
        while not (perf/"cpu-collectors/gce-packed-paths.json").is_file() and time.monotonic()<deadline:
            if "Traceback" in (t/"cpu-profile/packed-host.log").read_text():break
            time.sleep(10)
        cutoff=native(2**31)["version"];label="t4-replacement"
        limit=time.monotonic()+1050
        while time.monotonic()<limit:
            try:msg=analyze(label,intent["new_ranks"],cutoff,600,intent["old_ranks"])
            except (OSError,subprocess.SubprocessError,RuntimeError):time.sleep(10);continue
            if msg.startswith("COMPLETE"):break
            time.sleep(15)
        else:raise RuntimeError("No complete substitution window")
        info=read(hw/(label+".json"));ww=info["window"];actual=info["confirmed_ppo_by_rank"]
        assert all(actual.get(k,0)==0 for k in intent["old_ranks"])
        after=ww["steps"]/ww["elapsed_s"];before=a["steps"]/a["elapsed_s"]
        gpu_delta=comparison["incremental_cu_per_hour"];incumbent_cost=.26
        assert abs(read(hw/"retention-decision.json")["added_CU_per_hour"]-(2.33-incumbent_cost))<1e-5
        report=dict(incumbent=node,old_ranks=intent["old_ranks"],new_ranks=intent["new_ranks"],before=a,added=b,replacement=ww,
                    committed=actual,extra_effective_steps_h=(after-before)*3600,incremental_CU_h_if_replacing=gpu_delta-incumbent_cost,
                    marginal_steps_per_CU=(after-before)*3600/(gpu_delta-incumbent_cost),actual_billing_during_pause=inventory(),
                    partially_skipped_versions=info["unconfirmed_partial_updates"],fully_verified_sps=sum(actual.values())/ww["elapsed_s"])
        save(out/"substitution-comparison.json",report)
        print("Measured CPU replacement",before,after,report["marginal_steps_per_CU"],flush=True)
    except BaseException:
        save(out/"incumbent-resumed-after-error.json",operate("resume"));raise
if __name__=="__main__":
    if len(sys.argv)>1 and sys.argv[1]=="resume":
        v=operate("resume");save(out/"incumbent-resumed.json",v);print(v)
    else:run_trial()

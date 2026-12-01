"""Keep exclusive PPO and expanded on-policy G4 comparisons reproducible against the measured 144-env run."""
import fcntl
import hashlib
import json
import statistics
import subprocess
import sys
import time

from controller import d, name, out, read, remote, remote_program, save, upload

def call(source, timeout=40, **params):
    return json.loads(remote(name, remote_program(source, **params), timeout=timeout))

def timing_summary(result):
    warm = [trial for trial in result["trials"] if not trial["warmup"]]
    timings = [duration for trial in warm for duration in trial["ppo_seconds"]]
    normalized = statistics.median(trial["seconds_per_10000"] for trial in warm)
    return dict(cohort=result["cohort_sha256"], checkpoint=result["checkpoint_sha256"], updates=len(timings),
                seconds_per_10000=normalized, optimizer_only_rows_s=10000/normalized,
                ppo_median_s=statistics.median(timings), ppo_p95_s=sorted(timings)[-1] if len(timings)<20 else statistics.quantiles(timings,n=20)[-1],
                board_peak_bytes=max(trial["board_bound_bytes"] for trial in result["trials"]))

def exclusive_report(timing):
    l4 = read(out.parent/"matched-ppo.json")["raw"]["16384-e3"]
    a100 = read(out.parent/"trainer-hardware/matched-training-hardware.json")["result"]
    for original in (l4, a100):
        for k in ("cohort_sha256","checkpoint_sha256","native_train_sha256","config","minibatch","grad_accum","sources","effective_decisions"):
            assert original[k] == timing[k], k
    results = {k: timing_summary(v) for k,v in (("L4",l4),("A100",a100),("G4",timing))}
    loss_diff = max(abs(l-g) for a,b in zip(l4["trials"], timing["trials"]) for l,g in zip(a["policy_losses"], b["policy_losses"]))
    report = dict(hardware=results, L4_to_G4_speedup=results["L4"]["seconds_per_10000"]/results["G4"]["seconds_per_10000"],
                  max_policy_loss_abs_difference=loss_diff, batch=timing["config"], rows_per_repetition=timing["effective_decisions"],
                  cold_excluded=True, source_rows_are_benchmark_only=True)
    save(out/"exclusive-ppo-raw.json",timing)
    save(out/"exclusive-ppo-comparison.json",report)
    return report

def run():
    lock=(d/"scale-controller.lock").open("a")
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    for n in ("scale-learner.py", "combined-job.py", "pilot-ppo-audit.py"):
        p=d/n
        upload(n,p,hashlib.sha256(p.read_bytes()).hexdigest())
    while True:
        ready=call('''
p=w/"result.json"
print(json.dumps(dict(baseline=p.is_file(),matched=all((w/n).is_file() for n in ("matched-kit.tar","matched-kit-proof.json","matched-job.py")),
 failure=(w/"failure.json").is_file())))
''')
        if ready["failure"]:
            raise RuntimeError("The basic combined G4 experiment requires recovery")
        if ready["baseline"] and ready["matched"]:
            break
        time.sleep(12)
    started=call('''
f=w/"scale-launch.json"
if f.is_file():print(f.read_text())
else:
 with (w/"scale.log").open("ab") as log:
  child=subprocess.Popen([sys.executable,"-I","-u",str(w/"scale-learner.py")],cwd=w,stdout=log,stderr=log,stdin=subprocess.DEVNULL,start_new_session=True)
 data=dict(pid=child.pid,at=time.time(),boot=boot)
 tmp=f.with_suffix(".part");tmp.write_text(json.dumps(data));os.replace(tmp,f);print(json.dumps(data))
''')
    save(out/"scale-launch.json",started)
    observed = None
    while True:
        try:
            state=call('''
def read_or_none(p):return json.loads(p.read_text()) if p.is_file() else None
pid=json.loads((w/"scale-launch.json").read_text())["pid"];p=Path("/proc")/str(pid)/"cmdline"
print(json.dumps(dict(live=p.exists() and os.fsencode(w/"scale-learner.py") in p.read_bytes().split(bytes(1)),
 phase=read_or_none(w/"scale-phase.json"),exclusive=read_or_none(w/"matched-learner/timing.json"),expanded=read_or_none(w/"expanded/progress.json"),
 done=read_or_none(w/"scale-complete.json"),failure=read_or_none(w/"scale-failure.json"),time=time.time())))
''')
        except (OSError,RuntimeError,subprocess.SubprocessError):
            time.sleep(10)
            continue
        if state["exclusive"] and not observed:
            observed=exclusive_report(state["exclusive"])
            print("Exclusive G4 timing",observed["hardware"]["G4"], flush=True)
        save(out/"scale-latest.json",{k:v for k,v in state.items() if k!="exclusive"})
        if state["done"]:
            current=state["done"]["expanded"]
            previous=read(out/"combined-result.json")["steady"]
            keys=("layout","envs","wall_s","committed_steps","committed_sps","valid_committed_sps","gpu_util","cpu_util","sampled_cpu_cores",
                  "update_seconds","collect_share","ppo_share","peak_gpu_gib","peak_learner_gpu_gib","lowest_host_available_gib","stale_fraction","partial_updates")
            assert current["loaded"]["version"] == previous["loaded"]["version"] and current["native_sha256"] == previous["native_sha256"]
            measured={str(v["envs"]):{k:v[k] for k in keys} for v in (previous,current)}
            cost=read(d/"allocation.json")["marginal_cu_h"]
            for v in measured.values():
                v["CU_per_million_committed"]=cost*1e6/(3600*v["valid_committed_sps"])
            save(out/"scaled-coupled-comparison.json",dict(layouts=measured,exclusive=observed,
                 change_in_valid_rows_per_s=current["valid_committed_sps"]-previous["valid_committed_sps"],measured_at=state["time"]))
            subprocess.run([sys.executable,str(d/"evidence.py")],check=True,timeout=85)
            print("Expanded G4 timing",current["committed_sps"],current["update_seconds"],flush=True)
            return
        if state["failure"] or not state["live"]:
            raise RuntimeError("Inspect the G4 workload: "+str(state["failure"]))
        time.sleep(15)

if __name__=="__main__":
    run()

"""Record same-input G4 learner latency with and without active game samplers."""
import fcntl
import hashlib
import importlib
import statistics
import subprocess
import time

from controller import d, out, read, save, upload
scale = importlib.import_module("scale-controller")

def main():
    lock=(d/"contention-controller.lock").open("a")
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    path=d/"contention-job.py"
    upload(path.name,path,hashlib.sha256(path.read_bytes()).hexdigest())
    while not (out/"scaled-coupled-comparison.json").is_file():
        if (out/"scale-latest.json").is_file() and read(out/"scale-latest.json")["failure"]:
            raise RuntimeError("First finish the real expanded on-policy run")
        time.sleep(12)
    start=scale.call('''
f=w/"contention-launch.json"
if f.is_file():print(f.read_text())
else:
 with (w/"contention.log").open("ab") as log:
  p=subprocess.Popen([sys.executable,"-I","-u",str(w/"contention-job.py")],cwd=w,stdin=subprocess.DEVNULL,
   stdout=log,stderr=log,start_new_session=True)
 info=dict(pid=p.pid,boot=boot,at=time.time());temp=f.with_suffix(".new");temp.write_text(json.dumps(info));os.replace(temp,f)
 print(json.dumps(info))
''')
    save(out/"contention-launch.json",start)
    while True:
        try:
            state=scale.call('''
def read_or_none(p):return json.loads(p.read_text()) if p.is_file() else None
f=w/"matched-contention";job=read_or_none(w/"contention-launch.json");pr=Path("/proc")/str(job["pid"])/"cmdline"
print(json.dumps(dict(live=bool(pr.is_file() and os.fsencode(w/"contention-job.py") in pr.read_bytes().split(bytes(1))),
 phase=read_or_none(f/"active.json"),result=read_or_none(f/"result.json"),failure=read_or_none(w/"contention-failure.json"),at=time.time())))
''')
        except (OSError,RuntimeError,subprocess.SubprocessError):
            time.sleep(8)
            continue
        save(out/"contention-latest.json",{k:v for k,v in state.items() if k!="result"})
        data=state["result"]
        if data:
            baseline=read(out/"exclusive-ppo-raw.json")
            other=data["raw"]
            for k in ("cohort_sha256","checkpoint_sha256","native_train_sha256","effective_decisions","sources","config","minibatch","grad_accum","controlled_passes"):
                assert baseline[k]==other[k]
            idle=scale.timing_summary(baseline)
            loaded=scale.timing_summary(other)
            windows=[]
            for trial in other["trials"]:
                if trial["warmup"]:continue
                samples=[s for s in data["samples"] if trial["wall_start"]<=s["time"]<=trial["wall_end"]]
                assert len(samples)>=2 and samples[-1]["sampled_rows"]>samples[0]["sampled_rows"]
                windows.append(dict(sampled_steps=samples[-1]["sampled_rows"]-samples[0]["sampled_rows"],
                                    observed_for_s=samples[-1]["time"]-samples[0]["time"],
                                    gpu_busy=statistics.mean(s["gpu"] for s in samples),cpu_busy=statistics.mean(s["cpu"] for s in samples)))
            diff=max(abs(a-b) for l,r in zip(baseline["trials"],other["trials"]) for a,b in zip(l["policy_losses"],r["policy_losses"]))
            summary=dict(shape=data["shape"],exclusive=idle,under_continuous_simulation=loaded,actor_overlap=windows,
                         ppo_time_increase_pct=100*(loaded["seconds_per_10000"]/idle["seconds_per_10000"]-1),
                         max_policy_loss_abs_diff=diff,peak_learner_process_bytes=max(s["learner_bytes"] for s in data["samples"]),
                         actual_peak_board_bytes=max(s["board_bytes"] for s in data["samples"]),
                         definition="The actor-only load continuously drains real trajectories; its sampled rows are excluded from committed training throughput.")
            save(out/"contention-raw.json",data);save(out/"learner-contention-comparison.json",summary)
            print("Matched G4 trainer and sampler contention",summary,flush=True)
            return
        if state["failure"] or not state["live"]:
            raise RuntimeError("Inspect matched sampler load: "+str(state["failure"]))
        time.sleep(12)

if __name__=="__main__":
    main()

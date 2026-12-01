"""If capacity remains after the all-GPU test, evaluate a local CPU/GPU split without touching the canonical trainer."""
import fcntl
import hashlib
import importlib
import subprocess
import sys
import time

from controller import d, out, read, save, upload
scale=importlib.import_module("scale-controller")

def main():
    lock=(d/"hybrid-controller.lock").open("a")
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    for filename in ("pilot-ppo-audit.py","hybrid-job.py","g4_hybrid_actor.py"):
        path=d/filename;upload(filename,path,hashlib.sha256(path.read_bytes()).hexdigest())
    while not (out/"learner-contention-comparison.json").is_file():
        if (out/"contention-latest.json").is_file() and read(out/"contention-latest.json")["failure"]:
            raise RuntimeError("Complete the matched contention run before using its G4")
        time.sleep(12)
    other=read(out/"scale-latest.json")["done"]["expanded"]
    if other["valid_committed_sps"] >= 5000 and other["cpu_util"] >= 85:
        save(out/"hybrid-skipped.json",dict(reason="Existing combined configuration achieved the requested rate and CPU utilization"))
        return
    launch=scale.call('''
f=w/"hybrid-launch.json"
if f.is_file():print(f.read_text())
else:
 with (w/"hybrid.log").open("ab") as log:
  p=subprocess.Popen([sys.executable,"-I","-u",str(w/"hybrid-job.py")],cwd=w,stdin=subprocess.DEVNULL,stdout=log,stderr=log,start_new_session=True)
 rec=dict(pid=p.pid,boot=boot,at=time.time());tmp=f.with_suffix(".part");tmp.write_text(json.dumps(rec));os.replace(tmp,f)
 print(json.dumps(rec))
''')
    save(out/"hybrid-launch.json",launch)
    while True:
        try:
            state=scale.call('''
def read_or_none(p):return json.loads(p.read_text()) if p.is_file() else None
pid=json.loads((w/"hybrid-launch.json").read_text())["pid"];p=Path("/proc")/str(pid)/"cmdline"
print(json.dumps(dict(live=bool(p.exists() and os.fsencode(w/"hybrid-job.py") in p.read_bytes().split(bytes(1))),
 progress=read_or_none(w/"hybrid/progress.json"),done=read_or_none(w/"hybrid-complete.json"),failure=read_or_none(w/"hybrid-failure.json"),at=time.time())))
''')
        except (OSError,RuntimeError,subprocess.SubprocessError):
            time.sleep(9)
            continue
        save(out/"hybrid-latest.json",state)
        if state["done"]:
            value=state["done"];hybrid=value["point"]
            assert other["layout"]==hybrid["layout"] and other["loaded"]["version"]==hybrid["loaded"]["version"]
            fields=("valid_committed_sps","cpu_util","gpu_util","collect_share","ppo_share","update_seconds","peak_learner_gpu_gib",
                    "peak_gpu_gib","lowest_host_available_gib","wall_s","committed_steps","stale_fraction","sampled_cpu_cores","audited_valid_rows_by_rank")
            data={t:{k:r[k] for k in fields} for t,r in (("cuda",other),("mixed",hybrid))}
            save(out/"inference-device-comparison.json",dict(envs=hybrid["envs"],layouts=data,devices=value["devices"],
                 delta_valid_sps=hybrid["valid_committed_sps"]-other["valid_committed_sps"]))
            subprocess.run([sys.executable,str(d/"evidence.py")],check=True,timeout=80)
            return
        if state["failure"] or not state["live"]:
            raise RuntimeError("Inspect the hybrid workload: "+str(state["failure"]))
        time.sleep(16)

if __name__=="__main__":
    main()

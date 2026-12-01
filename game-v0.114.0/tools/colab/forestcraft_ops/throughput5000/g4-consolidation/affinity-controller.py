"""Deploy the production core-placement implementation and compare controlled 208/240-world G4 runs."""
import fcntl
import hashlib
import importlib
import io
import json
import subprocess
import sys
import tarfile
import time

from controller import d, name, out, read, remote, remote_program, root, save, upload
scale=importlib.import_module("scale-controller")

def stage():
    topology=read(out/"cpu-topology.json")
    nums=read(out/"numactl-preflight.json")
    assert nums["installed"] and nums["checked_masks"]==[topology["reserve"],topology["sampling"]]
    files={p:(root/p).read_bytes() for p in ("python/sts2rl/train.py","python/sts2rl/affinity.py")}
    hashes={k:hashlib.sha256(data).hexdigest() for k,data in files.items()}
    buf=io.BytesIO()
    with tarfile.open(fileobj=buf,mode="w") as tf:
        for k,data in files.items():
            m=tarfile.TarInfo(k);m.size=len(data);tf.addfile(m,io.BytesIO(data))
    code=remote_program('''
import io,tarfile,tempfile
origin=json.loads((b/"recovery/restored.json").read_text())["generation"]["runtime_stage"];src=b/origin/"release/game-v0.114.0"
profile=hashlib.sha256(json.dumps(hashes,sort_keys=True).encode()).hexdigest();stage="throughput5000/g4-affinity-"+profile[:12]
dest=b/stage;dest.mkdir(exist_ok=True);installed=dest/"release/game-v0.114.0"
if not installed.is_dir():
 tmp=Path(tempfile.mkdtemp(dir=dest));project=tmp/"game-v0.114.0"
 shutil.copytree(src,project,copy_function=os.link,symlinks=True,ignore=shutil.ignore_patterns("__pycache__","*.pyc"))
 with tarfile.open(fileobj=io.BytesIO(sys.stdin.buffer.read())) as tf:
  assert set(tf.getnames())==set(hashes)
  for n,h in hashes.items():
   data=tf.extractfile(n).read();assert hashlib.sha256(data).hexdigest()==h
   t=(project/n).with_suffix(".incoming");t.write_bytes(data);os.replace(t,project/n)
 os.rename(tmp,installed.parent)
for n,h in hashes.items():assert sha(installed/n)==h
check="import os,sys;sys.path.insert(0,sys.argv[1]);from sts2rl import train;from sts2rl.affinity import partition_cores;assert callable(train.local_process);print(partition_cores(os.sched_getaffinity(0),4))"
subprocess.run([sys.executable,"-B","-I","-c",check,str(installed/"python")],check=True,timeout=45,stdout=subprocess.DEVNULL)
topology.update(runtime_stage=stage,source_hashes=hashes,numactl=subprocess.check_output(["dpkg-query","-W","numactl"],text=True).strip().split()[-1])
(w/"pin-configuration.json").write_text(json.dumps(topology))
print(json.dumps(topology))
''',hashes=hashes,topology=topology)
    receipt=json.loads(remote(name,code,buf.getvalue(),timeout=100))
    save(out/"affinity-staged.json",receipt)
    return receipt

def main():
    lock=(d/"affinity-controller.lock").open("a")
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    for n in ("combined-job.py","affinity-job.py","g4_hybrid_actor.py","pilot-ppo-audit.py"):
        path=d/n;upload(n,path,hashlib.sha256(path.read_bytes()).hexdigest())
    stage()
    while not (out/"inference-device-comparison.json").is_file():
        if (out/"hybrid-latest.json").is_file() and read(out/"hybrid-latest.json")["failure"]:
            raise RuntimeError("First reconcile the device-placement comparison")
        time.sleep(6)
    start=scale.call('''
f=w/"affinity-launch.json"
if f.is_file():print(f.read_text())
else:
 with (w/"affinity.log").open("ab") as log:
  p=subprocess.Popen([sys.executable,"-I","-u",str(w/"affinity-job.py")],cwd=w,stdin=subprocess.DEVNULL,stdout=log,stderr=log,start_new_session=True)
 q=dict(pid=p.pid,at=time.time(),boot=boot);tmp=f.with_suffix(".next");tmp.write_text(json.dumps(q));os.replace(tmp,f);print(json.dumps(q))
''')
    save(out/"affinity-launch.json",start)
    while True:
        try:
            state=scale.call('''
def load(p):return json.loads(p.read_text()) if p.is_file() else None
pid=load(w/"affinity-launch.json")["pid"];p=Path("/proc")/str(pid)/"cmdline";labels=("pinned-208","pinned-240")
print(json.dumps(dict(live=bool(p.exists() and os.fsencode(w/"affinity-job.py") in p.read_bytes().split(bytes(1))),
 phase=load(w/"affinity-phase.json"),progress={l:load(w/l/"progress.json") for l in labels},
 masks={l:load(w/l/"cpu-masks.json") for l in labels},points={l:load(w/l/"result.json") for l in labels},
 done=load(w/"affinity-complete.json"),failure=load(w/"affinity-failure.json"),at=time.time())))
''')
        except (OSError,RuntimeError,subprocess.SubprocessError):
            time.sleep(8);continue
        save(out/"affinity-latest.json",state)
        if state["done"]:
            data=state["done"];values=[data["reference"],*[q["point"] for q in data["tests"]]]
            fields=("envs","layout","label","wall_s","committed_steps","valid_committed_sps","update_seconds","cpu_util","gpu_util",
                    "collect_share","ppo_share","sampled_cpu_cores","stale_fraction","lowest_host_available_gib","peak_learner_gpu_gib","peak_gpu_gib","loaded")
            rows=[{k:v[k] for k in fields} for v in values]
            save(out/"core-reservation-comparison.json",dict(cpu_ranks=data["cpu_ranks"],results=rows,
                 affinity=data["tests"][0]["affinity"][-1],affinity_240=data["tests"][1]["affinity"][-1],
                 reservation_delta_sps=rows[1]["valid_committed_sps"]-rows[0]["valid_committed_sps"],
                 concurrency_delta_sps=rows[2]["valid_committed_sps"]-rows[1]["valid_committed_sps"]))
            subprocess.run([sys.executable,str(d/"evidence.py")],check=True,timeout=85)
            return
        if state["failure"] or not state["live"]:raise RuntimeError(str(state["failure"]))
        time.sleep(16)

if __name__=="__main__":
    main()

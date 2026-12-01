"""Replay the locally verified packed FP32 paths on the physical GCE sampling host."""
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

d=Path(__file__).resolve().parent;c=d.parents[1]
sys.path.insert(0,str(c/"ritsu-06161"));from stage import remote,root,save
p=root/"python/runs/forestcraft_colab/performance_5000"
local=json.loads((p/"cpu-collectors/local-packed-paths.json").read_text())
assert "mismatches" in local["accuracy"]["split"] and local["summary"]["split"]["cpu_ms"]<local["summary"]["stock"]["cpu_ms"]
while not any((p/"collector-t4"/q).is_file() for q in ("mainline-comparison.json","candidate-release.json")):time.sleep(20)
job=(d/"packed-physical.py").read_bytes();name="/content/sv_rl/throughput5000/openmp-bench"
state=json.loads((p/"cpu-collectors/gce-openmp.json").read_text())
options=dict(w=name,boot=state["plan"]["boot"],weights=state["weight"],sha=hashlib.sha256(job).hexdigest())
pre="\n".join(k+"="+repr(v) for k,v in options.items())+"\n"
script='''
import fcntl,hashlib,json,os,subprocess,sys,time
from pathlib import Path
w=Path(w);assert Path("/proc/sys/kernel/random/boot_id").read_text().strip()==boot
lock=(w/"packed.lock").open("a");fcntl.flock(lock,fcntl.LOCK_EX)
receipt=w/"packed-start.json"
if receipt.exists():print(receipt.read_text());sys.exit()
plan=json.loads((w/"plan.json").read_text())
with (w/"actor.pt").open("rb") as f:assert hashlib.file_digest(f,"sha256").hexdigest()==weights
data=sys.stdin.buffer.read();assert hashlib.sha256(data).hexdigest()==sha;(w/"packed-physical.py").write_bytes(data)
pid=int(subprocess.check_output(["systemctl","show","forestcraft-gce-collector","-p","MainPID","--value"]))
pr=Path("/proc")/str(pid);env=dict(os.fsdecode(x).split("=",1) for x in (pr/"environ").read_bytes().split(bytes(1)) if b"=" in x)
assert "native-555cd56108db" in env.get("STS2_DLL","")
exe="/content/sv_rl/.venv/bin/python";assert os.path.samefile(exe,pr/"exe")
cmd=["nice","-n","16","timeout","--kill-after=10s","6m",exe,"-I","-u",str(w/"packed-physical.py"),"--project",plan["project"],
     "--weights",str(w/"actor.pt"),"--data",str(w/"observations.pkl"),"--config",plan["config"],"--threads","2","--out",str(w/"packed-result.json")]
with (w/"packed.log").open("wb") as log:
 proc=subprocess.Popen(cmd,env=env,start_new_session=True,cwd=w,stdin=subprocess.DEVNULL,stdout=log,stderr=log)
v=dict(pid=proc.pid,started=time.time(),serving_pid=pid,script=sha,boot=boot);receipt.write_text(json.dumps(v));print(json.dumps(v))
'''
def call(body,data=b""):
    for j in range(4):
        try:return json.loads(remote("gce",pre+body,data,timeout=60))
        except (RuntimeError,subprocess.TimeoutExpired) as exc:
            if j==3 or (isinstance(exc,RuntimeError) and "ssh:" not in str(exc)):raise
            time.sleep(6)
start=call(script,job)
print("Paired GCE compute probe",start["pid"],flush=True)
for _ in range(26):
    s=call('''import json,os
from pathlib import Path
w=Path(w);p=w/"packed-result.json";proc=Path("/proc")/str(json.loads((w/"packed-start.json").read_text())["pid"])/"cmdline"
print(json.dumps(dict(result=json.loads(p.read_text()) if p.exists() else None,live=proc.is_file() and str(w/"packed-physical.py").encode() in proc.read_bytes().split(bytes(1)))))
''')
    if s["result"]:
        rec=s["result"];assert rec["weights_sha256"]==state["weight"] and rec["threads"]==2 and rec["rows"]==295
        save(p/"cpu-collectors/gce-packed-paths.json",rec);print(rec["summary"],rec["accuracy"],flush=True);break
    if not s["live"]:raise RuntimeError("GCE packed probe stopped before completion")
    time.sleep(15)
else:raise TimeoutError("GCE packed compute probe")

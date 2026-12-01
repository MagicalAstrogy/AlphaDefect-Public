"""Run the frozen, paired native exams with the same CUDA device, seed list, and curriculum for all arms."""
import hashlib
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import pynvml

b=Path("/content/sv_rl");w=b/"throughput5000/short-ppo";control=b/"throughput5000/control"
def read(p):return json.loads(p.read_text())
def put(p,v):
    tmp=p.with_suffix(".pending");tmp.write_text(json.dumps(v,indent=2)+"\n");os.replace(tmp,p)
plan=read(w/"enqueued.json")
assert plan["quality"] and (w/"completed").is_file() and not (w/"failed").is_file()
primary=int((b/"forestcraft-job.pid").read_text());a=Path("/proc",str(primary),"cmdline").read_bytes().split(bytes(1))
assert os.fsencode(plan["source"]) in a
common=["--python-dir",str(Path(plan["source"]).parent),"--checkpoint",str(control/"last-before-ritsu.pt"),"--course",str(control/"course-at-handoff.json")]
cases=[("initial-exam","initial",16384,3)]+[("exam",f"{bs}-e{ep}",bs,ep) for bs,ep in plan["options"]]
pynvml.nvmlInit();gpu=pynvml.nvmlDeviceGetHandleByIndex(0)
peak=0
for action,name,bs,ep in cases:
    dest=w/name
    if (dest/"eval/paired-eval.json").is_file():continue
    # The production learner remains in charge of the GPU. The auxiliary examiner needs two inference contexts.
    while int(pynvml.nvmlDeviceGetMemoryInfo(gpu).used)>15_500_000_000:
        assert Path("/proc",str(primary),"cmdline").is_file()
        time.sleep(2)
    cmd=["nice","-n","15",sys.executable,"-I","-u",str(w/"short-study.py"),action,*common,"--output",str(dest),
         "--batch-steps",str(bs),"--epochs",str(ep),"--eval-runs","80"]
    with (w/("exam-"+name+".log")).open("ab") as f:
        proc=subprocess.Popen(cmd,stdout=f,stderr=f,stdin=subprocess.DEVNULL,cwd=b,start_new_session=True)
    try:
        while proc.poll() is None:
            current=int(pynvml.nvmlDeviceGetMemoryInfo(gpu).used)
            peak=max(peak,current)
            if current>18_800_000_000:raise RuntimeError("Auxiliary evaluation approached the board memory limit")
            time.sleep(.2)
        if proc.returncode:raise RuntimeError(f"Exam {name} exited {proc.returncode}")
        assert (dest/"eval/paired-eval.json").is_file()
    finally:
        if proc.poll() is None:
            os.killpg(proc.pid,signal.SIGTERM)
            try:proc.wait(12)
            except subprocess.TimeoutExpired:os.killpg(proc.pid,signal.SIGKILL);proc.wait()
put(w/"paired-exams.json",dict(cases=[name for _,name,_,_ in cases],seeds=80,peak_device_bytes=peak,finished=time.time(),overlapping_primary=primary))

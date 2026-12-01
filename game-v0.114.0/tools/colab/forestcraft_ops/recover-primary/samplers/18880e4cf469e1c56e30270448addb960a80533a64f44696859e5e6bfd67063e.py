"""Record board utilization, trainer residency and host memory during canonical G4 training."""
import fcntl
import json
import time
from pathlib import Path

import psutil
import pynvml as nv

b=Path("/content/sv_rl")
run=b/"runs/forestcraft"
lock=(run/".learner-gpu-sampler.lock").open("a")
fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
pid=int((b/"forestcraft-job.pid").read_text());cmd=Path("/proc")/str(pid)/"cmdline"
def active():
    try:return int((b/"forestcraft-job.pid").read_text())==pid and any(x.endswith(b"/train_defect.py") for x in cmd.read_bytes().split(bytes(1)))
    except FileNotFoundError:return False
for _ in range(100):
    if active():break
    time.sleep(.25)
assert active()
nv.nvmlInit();gpu=nv.nvmlDeviceGetHandleByIndex(0);psutil.cpu_percent(None)
seen=int(time.time()*1_000_000);per_pid=True
while active():
    start=time.time();cpu=[];busy=[];board=[];learner=[];sm=[];available=[]
    for _ in range(30):
        time.sleep(1)
        if not active():break
        mem=nv.nvmlDeviceGetMemoryInfo(gpu);cpu.append(psutil.cpu_percent(None));busy.append(nv.nvmlDeviceGetUtilizationRates(gpu).gpu)
        board.append(mem.used);available.append(psutil.virtual_memory().available)
        size=next((p.usedGpuMemory for p in nv.nvmlDeviceGetComputeRunningProcesses(gpu) if p.pid==pid),0)
        learner.append(size if size is not None and size<=mem.total else 0)
        if per_pid:
            try:
                records=nv.nvmlDeviceGetProcessUtilization(gpu,seen)
            except nv.NVMLError_NotFound:records=[]
            except nv.NVMLError_NotSupported:records=[];per_pid=False
            if records:seen=max(x.timeStamp for x in records)
            sm.append(max((x.smUtil for x in records if x.pid==pid),default=0))
    if not busy:break
    end=time.time()
    row=dict(start=start,end=end,n=len(busy),cpu=sum(cpu)/len(cpu),gpu=sum(busy)/len(busy),gpu_under_10=sum(x<10 for x in busy),
             peak_mib=max(board)/2**20,peak_learner_gpu_bytes=max(learner),min_available_gib=min(available)/2**30)
    with (run/"gpu_window.jsonl").open("a") as f:f.write(json.dumps(row)+"\n")
    if sm and per_pid:
        row=dict(sampler=3,time=end,start=start,pid=pid,samples=len(sm),learner_sm=sum(sm)/len(sm),active=sum(x>0 for x in sm),peak=max(sm))
        with (run/"learner_gpu.jsonl").open("a") as f:f.write(json.dumps(row)+"\n")

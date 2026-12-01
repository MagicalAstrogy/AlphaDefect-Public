import json, os, time
from pathlib import Path
import fcntl
import pynvml as nv

base = Path('/content/sv_rl')
runs = base / 'runs/forestcraft'
lock = (runs / '.learner-gpu-sampler.lock').open('a')
try:
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
except BlockingIOError:
    raise SystemExit(0)
nv.nvmlInit()
gpu = nv.nvmlDeviceGetHandleByIndex(0)
seen = int(time.time() * 1_000_000)
while True:
    pid = int((base / 'forestcraft-job.pid').read_text())
    args = Path(f'/proc/{pid}/cmdline')
    if not args.exists() or not any(a.endswith((b'/train_defect.py', b'/forestcraft-job.sh')) for a in args.read_bytes().split(b'\0')):
        break
    start = time.time()
    samples = []
    for _ in range(30):
        time.sleep(1)
        try:
            records = nv.nvmlDeviceGetProcessUtilization(gpu, seen)
        except nv.NVMLError_NotFound:
            records = []
        # One observation per wall-clock second. The driver timestamps each PID independently.
        owned = [x.smUtil for x in records if x.pid == pid]
        samples.append(max(owned, default=0))
        if records:
            seen = max(x.timeStamp for x in records)
    result = dict(sampler=2, time=time.time(), start=start, pid=pid, samples=len(samples),
                  learner_sm=round(sum(samples)/len(samples), 2), active=sum(x>0 for x in samples),
                  peak=max(samples))
    with (runs/'learner_gpu.jsonl').open('a') as f:
        f.write(json.dumps(result)+'\n')

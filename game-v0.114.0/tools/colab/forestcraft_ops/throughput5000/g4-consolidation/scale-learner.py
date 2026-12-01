"""Measure the exclusive G4 optimizer and then genuine on-policy training with 208 local environments."""
import fcntl
import importlib.util
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import psutil
import pynvml as nv

w = Path(__file__).resolve().parent
b = Path("/content/sv_rl")
spec = importlib.util.spec_from_file_location("combined", w/"combined-job.py")
combined = importlib.util.module_from_spec(spec)
spec.loader.exec_module(combined)
read, save = combined.read, combined.save

def wait_for_empty_gpu(gpu):
    for _ in range(30):
        clients = nv.nvmlDeviceGetComputeRunningProcesses(gpu)
        if not clients:
            return
        time.sleep(2)
    raise RuntimeError("The previous G4 workload still holds a compute context")

def exclusive():
    folder = w/"matched-learner"
    folder.mkdir(exist_ok=True)
    for original, member in (("matched-kit.tar","kit.tar"), ("matched-kit-proof.json","kit-proof.json"), ("matched-job.py","job.py")):
        dest = folder/member
        if not dest.exists():
            os.link(w/original, dest)
    timing = folder/"timing.json"
    if timing.is_file():
        return read(timing)
    assert not (folder/"process.json").exists()
    if not (folder/"inductor").exists():
        (folder/"inductor").symlink_to(w/"inductor", target_is_directory=True)
    with (folder/"job.log").open("ab") as log:
        proc = subprocess.Popen([sys.executable, "-I", "-u", str(folder/"job.py")], cwd=folder, stdout=log, stderr=log)
        save(folder/"process.json", dict(pid=proc.pid, at=time.time(), device="exclusive"))
        if proc.wait() != 0:
            raise RuntimeError("The exclusive G4 PPO replay failed")
    return read(timing)

def main():
    lock = (w/"scale-learner.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX|fcntl.LOCK_NB)
    assert Path("/proc/self/cgroup").read_text().strip()=="0::/"
    nv.nvmlInit()
    gpu = nv.nvmlDeviceGetHandleByIndex(0)
    baseline = read(w/"steady/result.json")
    assert baseline["wall_s"] >=600 and baseline["partial_updates"] == [] and baseline["layout"]==[8,18]
    wait_for_empty_gpu(gpu)
    save(w/"scale-phase.json", dict(phase="exclusive", at=time.time()))
    replay=exclusive()
    kit = read(w/"matched-kit-proof.json")
    assert replay["cohort_sha256"] == kit["cohort_sha256"] and replay["checkpoint_sha256"] == kit["checkpoint_sha256"]
    assert replay["config"] == [16384,3] and replay["effective_decisions"] == 65536
    assert all(t["epochs"] == [3]*4 for t in replay["trials"])
    wait_for_empty_gpu(gpu)
    restored = read(b/"recovery/restored.json")["generation"]
    profile = read(b/"recovery/profile.json")
    config = read(b/"memory-update/train-config.json")
    env = dict(os.environ)
    env.update(profile["env"])
    env.update(TORCHINDUCTOR_CACHE_DIR=str(w/"inductor"), PYTHONUNBUFFERED="1")
    available = psutil.virtual_memory().available/2**30
    # The 144-environment run supplies an observed floor. Keep an above-observed per-process headroom.
    empiric_extra = max(0, int((baseline["lowest_host_available_gib"]-10)/.90))
    per = min(26, (144+empiric_extra)//8)
    assert per > 18 and available > 135
    shape = [8, per]
    save(w/"scale-phase.json", dict(phase="expanded", at=time.time(), shape=shape, effective_cpus=len(os.sched_getaffinity(0)),
                                   old_min_available_gib=baseline["lowest_host_available_gib"], current_available_gib=available))
    point=combined.point("expanded", shape, 600, config, restored, profile, env, minimum_warm_updates=16)
    assert point["wall_s"] >= 600 and point["external_rows"] == 0 and point["partial_updates"] == []
    save(w/"scale-complete.json", dict(at=time.time(), cohort=kit["cohort_sha256"], expanded=point))

if __name__ == "__main__":
    try:
        main()
    except BaseException as exc:
        save(w/"scale-failure.json", dict(at=time.time(), error=type(exc).__name__, detail=str(exc)[-350:]))
        raise

"""Time the same frozen PPO updates while the selected G4 actors continuously simulate real Forestcraft games."""
import collections
import hashlib
import json
import multiprocessing
import os
import queue
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

w = Path(__file__).resolve().parent
b = Path("/content/sv_rl")
dest = w/"matched-contention"

def read(path):
    return json.loads(path.read_text())

def save(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2))
    os.replace(tmp, path)

def main():
    import psutil
    import pynvml as nv
    assert Path("/proc/self/cgroup").read_text().strip() == "0::/"
    result = read(w/"scale-complete.json")["expanded"]
    shape = result["layout"]
    dest.mkdir(exist_ok=False)
    profiles = read(b/"recovery/profile.json")["env"]
    os.environ.update(profiles)
    base = read(b/"recovery/restored.json")["generation"]
    game = b/base["runtime_stage"]/"release/game-v0.114.0"
    sys.path.insert(0, str(game/"python"))
    import numpy as np
    import torch
    from sts2rl.actor import run_actor
    from sts2rl.config import TrainConfig
    torch.set_num_threads(1)
    cfg = TrainConfig.from_args(["--config",str(b/"memory-update/train-config.json")])
    cfg.actors, cfg.envs_per_actor = shape
    cfg.run_dir = str(dest/"sampling")
    Path(cfg.run_dir).mkdir()
    shutil.copyfile(b/"runs/forestcraft/archetypes_state.json", Path(cfg.run_dir)/"archetypes_state.json")
    assert cfg.actor_device == "cuda" and cfg.rolling_archetypes and cfg.nostalgic_cards and cfg.full_card_pool
    assert not cfg.deck_shaping and not cfg.wp_shaping and not cfg.skip_easy
    ck = torch.load(b/"runs/forestcraft/latest.pt", map_location="cpu", weights_only=False, mmap=True)
    ver = ck["version"]
    weights = dest/"sampling.pt"
    torch.save(dict(state=ck["state"], version=ver, progress=ck["progress"], shaping=0.), weights)
    del ck
    nv.nvmlInit()
    gpu = nv.nvmlDeviceGetHandleByIndex(0)
    for _ in range(35):
        if not nv.nvmlDeviceGetComputeRunningProcesses(gpu):
            break
        time.sleep(2)
    else:
        raise RuntimeError("An earlier GPU computation is still running")
    context = multiprocessing.get_context("spawn")
    stop = context.Event()
    channel = context.Queue(maxsize=max(64,int(cfg.queue_steps*cfg.batch_steps/cfg.queue_item_steps)))
    actors = [context.Process(target=run_actor, args=(r,cfg,str(weights),channel,stop),daemon=True) for r in range(shape[0])]
    counts = collections.Counter()
    errors = []
    def drain():
        while not stop.is_set():
            try:
                kind, rank, traj = channel.get(timeout=1.)
            except queue.Empty:
                continue
            if kind == "error":
                errors.append(str(traj)[-500:]); stop.set(); return
            if kind == "traj":
                if not np.all(traj["vers"]==ver) or not np.all(traj["ragged"].header[:,0]==30):
                    errors.append("Unexpected source policy or observation version");stop.set();return
                counts[rank] += int(traj["len"])
    reader = threading.Thread(target=drain,daemon=True)
    process = None
    try:
        for actor in actors:
            actor.start()
        reader.start()
        deadline = time.monotonic()+300
        while time.monotonic() < deadline:
            if errors:
                raise RuntimeError(errors[0])
            if len(counts)==shape[0] and min(counts.values())>=128:
                break
            time.sleep(2)
        else:
            raise TimeoutError("The frozen sampler did not produce real trajectories on all ranks")
        matched = w/"matched-learner"
        payload = matched/"payload"
        original = (payload/"replay-native.py").read_bytes()
        assert hashlib.sha256(original).hexdigest()==read(matched/"kit-proof.json")["files"]["replay-native.py"]
        old_guard = b"assert not cuda or bound<19_000_000_000,result"
        new_guard = b"assert not cuda or reserved<19_000_000_000,result"
        old_idle = b'assert external<1_500_000_000,"Replay needs an idle GPU"'
        loaded_gpu = b'assert external>0 and torch.cuda.mem_get_info()[0]>19_000_000_000,"Replay needs GPU headroom for the learner"'
        actual_clients={p.pid for p in nv.nvmlDeviceGetComputeRunningProcesses(gpu)}
        assert actual_clients == {p.pid for p in actors}, (actual_clients, [p.pid for p in actors])
        assert original.count(old_guard)==original.count(old_idle)==1
        replay = dest/"replay-with-actors.py"
        start_marker=b"            try:\n                for start in range(0,a.decisions,a.batch_steps):"
        result_marker=b"            results.append(result)"
        assert original.count(start_marker)==original.count(result_marker)==1
        measured=original.replace(old_guard,new_guard).replace(old_idle,loaded_gpu).replace(start_marker,b"            trial_wall_start=time.time()\n"+start_marker)
        replay.write_bytes(measured.replace(result_marker,b"            result.update(wall_start=trial_wall_start,wall_end=time.time())\n"+result_marker))
        # NVML in the parent additionally checks the replay PID including its context.
        # The original benchmark continues to retain the actual board peak separately.
        summary = read(payload/"kit.json")
        batches = sorted(summary["batches"])
        training = matched/"release/game-v0.114.0"
        env = dict(os.environ, TORCHINDUCTOR_CACHE_DIR=str(matched/"inductor"), TORCHINDUCTOR_COMPILE_THREADS="2")
        output = dest/"timing.json"
        args=[sys.executable,"-I","-u",str(replay),"--python-dir",str(training/"python"),"--checkpoint",str(payload/"checkpoint.pt"),
              "--batches",*[str(matched/"batches"/item) for item in batches],"--output",str(output),
              "--batch-steps","16384","--epochs","3","--fixed-passes"]
        at=time.time();before=dict(counts);samples=[]
        psutil.cpu_percent(None)
        with (dest/"replay.log").open("ab") as log:
            process=subprocess.Popen(args,cwd=dest,env=env,stdout=log,stderr=log)
            save(dest/"active.json",dict(learner=process.pid,actor_pids=[p.pid for p in actors],shape=shape,at=at,counts=before))
            while process.poll() is None:
                usage=nv.nvmlDeviceGetUtilizationRates(gpu)
                procs=nv.nvmlDeviceGetComputeRunningProcesses(gpu)
                learner_memory=max((p.usedGpuMemory or 0 for p in procs if p.pid==process.pid),default=0)
                board=nv.nvmlDeviceGetMemoryInfo(gpu)
                available=psutil.virtual_memory().available
                samples.append(dict(time=time.time(),cpu=psutil.cpu_percent(None),gpu=usage.gpu,learner_bytes=learner_memory,
                                    board_bytes=board.used,available_bytes=available,sampled_rows=sum(counts.values())))
                if errors or learner_memory>=19_000_000_000 or available<3*2**30 or board.free<512*2**20:
                    raise RuntimeError(errors[0] if errors else "The co-located load exceeded its available memory")
                if time.time()-at>580:
                    raise TimeoutError("Matched PPO under sampler load did not finish")
                time.sleep(1)
        if process.returncode:
            raise RuntimeError("The matched PPO process failed with status "+str(process.returncode))
        r=read(output)
        assert r["cohort_sha256"]==summary["cohort_sha256"] and r["checkpoint_sha256"]==summary["checkpoint_sha256"]
        assert all(t["epochs"]==[3]*4 for t in r["trials"]) and all(counts[k]>before[k] for k in before)
        save(dest/"result.json",dict(boot=result["boot"],shape=shape,outside_actors=False,actor_policy=ver,
            actor_counts_before=before,actor_counts_after=dict(counts),sampled_rows_excluded_from_committed_throughput=True,
            reference_script_sha256=hashlib.sha256(original).hexdigest(),sampler_load_script_sha256=hashlib.sha256(replay.read_bytes()).hexdigest(),
            change_to_replay="Trial timestamps, verified sampler-only residency and available learner headroom, and a trainer-only memory limit with an independent per-process NVML guard.",
            raw=r,samples=samples,finished=time.time()))
    finally:
        if process and process.poll() is None:
            process.terminate()
            try:process.wait(timeout=15)
            except subprocess.TimeoutExpired:process.kill();process.wait()
        stop.set()
        deadline=time.monotonic()+35
        for actor in actors:
            if actor.pid is None:continue
            actor.join(timeout=max(0,deadline-time.monotonic()))
            if actor.is_alive():actor.terminate();actor.join(3)
        if reader.is_alive():reader.join(timeout=2)

if __name__=="__main__":
    try:
        main()
    except BaseException as exc:
        save(w/"contention-failure.json",dict(error=type(exc).__name__,detail=str(exc)[-420:],at=time.time()))
        raise

"""Measure core reservation at fixed concurrency and then raise the number of local simulations."""
import importlib
import json
import os
import sys
import threading
import time
from pathlib import Path

w=Path(__file__).resolve().parent
sys.path.insert(0,str(w))
scale=importlib.import_module("scale-learner")
combined=scale.combined
read,save=combined.read,combined.save

def verify_masks(folder, worlds, learner_cpus, simulation_cpus, done, errors):
    import psutil
    def check(proc,allowed):
        observed=set()
        for thread in proc.threads():
            try:mask=frozenset(os.sched_getaffinity(thread.id))
            except ProcessLookupError:continue
            assert mask and mask<=allowed,(proc.pid,thread.id,sorted(mask),sorted(allowed))
            observed.add(tuple(sorted(mask)))
        return observed
    receipts=[]
    try:
        while not done.wait(3):
            bindings=list((folder/"actor-devices").glob("rank-*.json"))
            if len(bindings)!=8:continue
            pids={read(path)["pid"] for path in bindings}
            learner=psutil.Process(read(folder/"process.json")["pid"])
            sims=[];evals=[]
            try:
                children=learner.children(recursive=True)
                natives=[p for p in children if p.name()=="dotnet" and any(a.endswith("/Sts2Headless.dll") for a in p.cmdline())]
                sims=[p for p in natives if p.ppid() in pids]
                evals=[p for p in natives if p.ppid() not in pids]
                if len(sims)<worlds:continue
                lm=check(learner,learner_cpus);am=set()
                for pid in pids:am.update(check(psutil.Process(pid),simulation_cpus))
                nm=set()
                for p in natives:nm.update(check(p,simulation_cpus))
                evaluation=[p for p in learner.children() if p.pid not in pids and any("spawn_main" in s for s in p.cmdline())]
                if not evaluation:continue
                em=set()
                for parent in evaluation:
                    em.update(check(parent,simulation_cpus))
                    for p in parent.children(recursive=True):
                        if p.name()!="dotnet":em.update(check(p,simulation_cpus))
            except (psutil.NoSuchProcess,FileNotFoundError):continue
            receipts.append(dict(at=time.time(),learner=learner.pid,actors=sorted(pids),evaluation=[p.pid for p in evaluation],
                simulation_engines=len(sims),evaluation_engines=len(evals),learner_masks=sorted(lm),actor_masks=sorted(am),
                native_masks=sorted(nm),evaluation_masks=sorted(em)))
            save(folder/"cpu-masks.json",receipts)
            if any(x["evaluation_engines"] for x in receipts) and len(receipts)>=2:return
            if done.wait(18):break
    except BaseException as exc:
        errors.append(repr(exc))
        save(folder/"cpu-mask-error.json",dict(error=repr(exc),at=time.time()))

def main():
    import pynvml as nv
    assert Path("/proc/self/cgroup").read_text().strip()=="0::/"
    nv.nvmlInit();gpu=nv.nvmlDeviceGetHandleByIndex(0)
    topology=read(w/"pin-configuration.json")
    original=read(w/"scale-complete.json")["expanded"]
    mixed=read(w/"hybrid-complete.json")["point"]
    choose_cpu=mixed["valid_committed_sps"]>original["valid_committed_sps"]
    reference=mixed if choose_cpu else original
    config=read(scale.b/"memory-update/train-config.json")
    profile=read(scale.b/"recovery/profile.json")
    meta=dict(read(scale.b/"recovery/restored.json")["generation"],runtime_stage=topology["runtime_stage"])
    env=dict(os.environ);env.update(profile["env"])
    # An empty list still records the observed model device on every all-CUDA rank.
    env.update(TORCHINDUCTOR_CACHE_DIR=str(w/"inductor"),PYTHONUNBUFFERED="1",FORESTCRAFT_RESERVE_CORES="4",
               FORESTCRAFT_PILOT_CPU_RANKS=json.dumps([6,7] if choose_cpu else []))
    points=[]
    for worlds in (208,240):
        label="pinned-"+str(worlds);folder=w/label
        if (folder/"result.json").exists():
            point=read(folder/"result.json")
        else:
            scale.wait_for_empty_gpu(gpu)
            errors=[];done=threading.Event()
            watcher=threading.Thread(target=verify_masks,args=(folder,worlds,set(topology["reserve"]),set(topology["sampling"]),done,errors),daemon=True)
            watcher.start()
            save(w/"affinity-phase.json",dict(label=label,worlds=worlds,at=time.time(),gpu_actors=6 if choose_cpu else 8,reference=reference["label"]))
            try:
                point=combined.point(label,[8,worlds//8],600,config,meta,profile,env,minimum_warm_updates=16)
            finally:
                done.set();watcher.join(15)
            if errors:raise RuntimeError(errors[0])
        masks=read(folder/"cpu-masks.json")
        assert any(v["simulation_engines"]==worlds and len(v["actors"])==8 and v["evaluation"] for v in masks)
        assert point["wall_s"]>=600 and not point["partial_updates"] and point["external_rows"]==0
        points.append(dict(point=point,affinity=masks))
    save(w/"affinity-complete.json",dict(at=time.time(),cpu_ranks=[6,7] if choose_cpu else [],reference=reference,tests=points))

if __name__=="__main__":
    try:main()
    except BaseException as exc:
        save(w/"affinity-failure.json",dict(at=time.time(),error=type(exc).__name__,detail=str(exc)[-450:]))
        raise

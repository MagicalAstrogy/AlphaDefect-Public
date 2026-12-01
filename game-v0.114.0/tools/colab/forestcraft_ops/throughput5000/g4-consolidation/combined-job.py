"""Benchmark real on-policy Forestcraft updates on one G4, with all simulation and PPO on the same VM."""
import hashlib
import json
import math
import os
import shutil
import signal
import statistics
import subprocess
import sys
import time
from pathlib import Path

w=Path(__file__).resolve().parent;b=Path("/content/sv_rl")
def read(p):return json.loads(p.read_text())
def save(p,v):
    t=p.with_suffix(".tmp");t.write_text(json.dumps(v,indent=2));os.replace(t,p)
def sha(p):
    with p.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()
def records(p,offset=0):
    if not p.is_file():return []
    with p.open("rb") as f:
        f.seek(offset);return [json.loads(l) for l in f if l.endswith(b"\n")]

def role_cpu_times(learner):
    import psutil
    processes = {}
    for process in [learner, *learner.children(recursive=True)]:
        try:
            with process.oneshot():
                name = process.name()
                role = "learner" if process.pid == learner.pid else ("simulation" if name == "dotnet" else "other")
                times = process.cpu_times()
                processes[(process.pid, process.create_time())] = (role, times.user + times.system)
        except psutil.NoSuchProcess:
            continue
    return processes

def point(label,shape,seconds,base,meta,profile,env,minimum_warm_updates=0):
    import psutil
    import pynvml as nv
    root=w/label;dst=root/"run";root.mkdir(exist_ok=False)
    shutil.copytree(b/"runs/forestcraft",dst,ignore=shutil.ignore_patterns("train.log","mastered.pt"))
    assert sha(dst/"latest.pt")==meta["checkpoint_sha256"] and not read(dst/"archetypes_state.json")["mastered"]
    cfg=dict(base,actors=shape[0],envs_per_actor=shape[1],bridge_port=0,run_dir=str(dst))
    assert cfg["rolling_archetypes"] and cfg["full_card_pool"] and cfg["nostalgic_cards"] and cfg["max_policy_lag"]==6 and cfg["epochs"]==3
    assert cfg["learner_compile"] and cfg["minibatch"]==1024 and cfg["eval_workers"]==2 and cfg["eval_envs"]==2
    save(root/"input.json",cfg)
    stage=b/meta["runtime_stage"];entry=stage/"release/game-v0.114.0/python/train_defect.py"
    shutil.copyfile(w/"pilot-ppo-audit.py",root/"ppo-audit.py");save(root/"learner-switch.json",dict(version=meta["version"],sha256=meta["checkpoint_sha256"],isolated_g4_pilot=True))
    pos=(dst/"log.jsonl").stat().st_size
    args=[sys.executable,"-I","-u",str(root/"ppo-audit.py"),str(entry),"--config",str(root/"input.json")]
    if env.get("FORESTCRAFT_RESERVE_CORES"):
        affinity = entry.parent/"sts2rl/affinity.py"
        args=[sys.executable,"-I",str(affinity),"--reserve-cores",env["FORESTCRAFT_RESERVE_CORES"],"--",*args]
    with (root/"train.log").open("ab") as log:
        proc=subprocess.Popen(args,cwd=b,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=log,start_new_session=True)
    save(root/"process.json",dict(pid=proc.pid,args=args,baseline=meta["version"],shape=shape,started=time.time()))
    started=time.time();last_seen=started;last_version=meta["version"];samples=[];first=None;anchor=None;end_rec=None
    psutil.cpu_percent(None);gpu=nv.nvmlDeviceGetHandleByIndex(0)
    learner = psutil.Process(proc.pid)
    last_cpu = {}
    last_cpu_at = 0.0
    role_windows = []
    try:
        while end_rec is None:
            now=time.time()
            if proc.poll() is not None:raise RuntimeError(f"G4 pilot trainer returned {proc.returncode} in {label}")
            stats=nv.nvmlDeviceGetUtilizationRates(gpu);mem=nv.nvmlDeviceGetMemoryInfo(gpu);ram=psutil.virtual_memory()
            process_gpu=next((x.usedGpuMemory for x in nv.nvmlDeviceGetComputeRunningProcesses(gpu) if x.pid==proc.pid),0)
            if process_gpu is None or process_gpu>mem.total:process_gpu=0
            samples.append(dict(at=now,gpu=stats.gpu,used_gib=mem.used/2**30,learner_gib=process_gpu/2**30,cpu=psutil.cpu_percent(None),available_gib=ram.available/2**30))
            if now-last_cpu_at >= 10:
                times = role_cpu_times(learner)
                if last_cpu:
                    window = dict(start=last_cpu_at, end=now, cores={})
                    for identity, (role, value) in times.items():
                        if identity in last_cpu:
                            cores = (value-last_cpu[identity][1])/(now-last_cpu_at)
                            window["cores"][role] = window["cores"].get(role,0.0) + cores
                    role_windows.append(window)
                last_cpu, last_cpu_at = times, now
            if process_gpu>19_000_000_000:raise ArithmeticError("The PPO learner exceeded its 19 GB reference limit")
            if mem.free<512*2**20:raise ArithmeticError("Insufficient device memory for the combined learner and actors")
            if ram.available<2*2**30:raise ArithmeticError("Insufficient host memory to continue this layout")
            committed=records(dst/"log.jsonl",pos);audit={x["version"]:x for x in records(root/"ppo-ranks.jsonl")}
            if committed and committed[-1]["version"]>last_version:last_version=committed[-1]["version"];last_seen=now
            if (root/"audit-errors.jsonl").exists() and (root/"audit-errors.jsonl").stat().st_size:raise RuntimeError("Source recording failed in G4 pilot")
            if now-last_seen>1100:raise TimeoutError("G4 has not committed another optimizer update")
            limited=[x for x in committed if x["version"] in audit and x["epochs"]>0 and x["nan_skipped"]==0]
            if len(limited)>1 and first is None:first=limited[1]["time"]
            if first is not None and anchor is None:
                anchor=next((x for x in limited if x["time"]>=first+(120 if seconds>=600 else 45)
                             and x["version"]-meta["version"]>=minimum_warm_updates),None)
            if anchor is not None:end_rec=next((x for x in limited if x["time"]-anchor["time"]>=seconds),None)
            if int(now)%10<2:save(root/"progress.json",dict(layout=shape,version=last_version,first=first,anchor=anchor["version"] if anchor else None,elapsed=now-started,device=samples[-1]))
            if end_rec is None:time.sleep(2)
        proof=read(root/"loaded-checkpoint.json")
        assert proof["version"]==meta["version"] and all(proof[k] for k in ("model_equal","optimizer_state_equal","muon_equal","ema_equal"))
        i,j=anchor["version"],end_rec["version"];subset=[x for x in committed if i<x["version"]<=j]
        assert [x["version"] for x in subset]==list(range(i+1,j+1))
        total=end_rec["total_steps"]-anchor["total_steps"];dur=end_rec["time"]-anchor["time"];prev=anchor["total_steps"];contrib={};bad=[]
        for x in subset:
            rec=audit[x["version"]];assert x["remote_used"]==0 and rec["total_steps"]==x["total_steps"] and x["total_steps"]-prev==rec["rows"]
            assert set(map(int,rec["ranks"]))<=set(range(shape[0]));assert sum(q["used"] for q in rec["ranks"].values())==rec["rows"]
            if x["nan_skipped"] or not x["epochs"]:bad.append(x["version"])
            else:
                for rank,record in rec["ranks"].items():contrib[rank]=contrib.get(rank,0)+record["used"]
            prev=x["total_steps"]
        assert set(map(int,contrib))==set(range(shape[0]))
        sampled=[v for v in samples if anchor["time"]<=v["at"]<=end_rec["time"]];assert sampled
        native=[q for q in psutil.Process(proc.pid).children(recursive=True) if q.name()=="dotnet" and any(v.endswith("/Sts2Headless.dll") for v in q.cmdline())]
        assert len(native)>=shape[0]*shape[1]
        eng=next(Path(v) for v in native[0].cmdline() if v.endswith("/Sts2Headless.dll"))
        expected_native=read(b/"recovery/runtime-files.json")["game-v0.114.0/engine/Sts2Headless/bin/Release/net9.0/Sts2Headless.dll"][0]
        assert sha(eng)==expected_native
        received=sum(sum(v[0] for v in x["rank_lag"].values()) for x in subset);stale=sum(x["stale_steps"] for x in subset)
        result=dict(label=label,layout=shape,envs=shape[0]*shape[1],first=i+1,last=j,wall_s=dur,committed_steps=total,committed_sps=total/dur,
            audited_valid_rows_by_rank=contrib,partial_updates=bad,external_rows=0,loaded=proof,native_engines=len(native),native_sha256=sha(eng),
            collect_share=sum(x["t_collect"] for x in subset)/dur,ppo_share=sum(x["t_ppo"] for x in subset)/dur,
            gpu_util=sum(x["gpu"] for x in sampled)/len(sampled),cpu_util=sum(x["cpu"] for x in sampled)/len(sampled),
            peak_gpu_gib=max(x["used_gib"] for x in samples),peak_learner_gpu_gib=max(x["learner_gib"] for x in samples),total_device_gib=mem.total/2**30,lowest_host_available_gib=min(x["available_gib"] for x in samples),
            stale_fraction=stale/received if received else None,stale=stale,received=received,boot=Path("/proc/sys/kernel/random/boot_id").read_text().strip(),course=read(dst/"archetypes_state.json"))
        complete_windows = [s for s in role_windows if anchor["time"] <= s["start"] and s["end"] <= end_rec["time"]]
        result["sampled_cpu_cores"] = {
            role: statistics.mean(s["cores"].get(role, 0.0) for s in complete_windows)
            for role in ("learner", "simulation", "other") if complete_windows
        }
        result["update_seconds"] = {}
        for key in ("t_collect", "t_prep", "t_ppo", "t_mb_wait"):
            times = sorted(x[key] for x in subset)
            result["update_seconds"][key] = {"median": statistics.median(times), "p95": times[math.ceil(.95*len(times))-1]}
        result["steps_in_valid_updates"] = sum(contrib.values())
        result["valid_committed_sps"] = sum(contrib.values())/dur
        save(root/"result.json",result);return result
    finally:
        if proc.poll() is None:
            proc.terminate()
            try:proc.wait(timeout=60)
            except subprocess.TimeoutExpired:os.killpg(proc.pid,signal.SIGKILL);proc.wait()
        try:os.killpg(proc.pid,signal.SIGTERM)
        except ProcessLookupError:pass
def main():
    import psutil
    import pynvml as nv
    nv.nvmlInit()
    assert Path("/proc/self/cgroup").read_text().strip()=="0::/"
    restored=read(b/"recovery/restored.json");meta=restored["generation"]
    profile=read(b/"recovery/profile.json");base=read(b/"memory-update/train-config.json")
    assert sha(b/"runs/forestcraft/latest.pt")==meta["checkpoint_sha256"]
    assert base["character"].endswith("FORESTCRAFT_CHARACTER") and meta["archive_sha256"]==read(b/meta["runtime_stage"]/"manifest.json")["bundle"]
    env=dict(os.environ)
    env.update(profile["env"]);env["TORCHINDUCTOR_CACHE_DIR"]=str(w/"inductor");env["PYTHONUNBUFFERED"]="1"
    cores=len(os.sched_getaffinity(0))
    lim=Path("/sys/fs/cgroup/cpu.max")
    if lim.is_file():
        quota,period=lim.read_text().split()
        if quota!="max":cores=min(cores,max(1,int(quota)//int(period)))
    mem=psutil.virtual_memory().available/2**30
    # Use the observed upper-tail per-process private memory from this campaign (0.82 GiB),
    # plus the learner, evaluation and actor process allowance. Monitor the live working set at each point.
    budget=max(4,math.floor((mem-8)/.90))
    shapes=[]
    for factor in (1.75,3.0):
        target=max(4,min(budget,round(factor*cores)));actors=min(8,max(2,math.ceil(target/16)))
        per=max(2,target//actors);shape=[actors,per]
        if shape not in shapes:shapes.append(shape)
    save(w/"plan.json",dict(effective_cpus=cores,available_gib=mem,devices=["cuda learner","cuda actors","local .NET engines"],shapes=shapes,checkpoint_sha256=meta["checkpoint_sha256"],version=meta["version"]))
    results=[]
    for i,shape in enumerate(shapes):
        try:result=point("layout-"+str(i+1),shape,75,base,meta,profile,env);results.append(result)
        except ArithmeticError as exc:save(w/("layout-"+str(i+1)+"-resource-stop.json"),dict(shape=shape,error=str(exc)))
    if not results:raise RuntimeError("No initial coupled layout fit the available device")
    best=max(results,key=lambda q:q["committed_sps"])
    final=point("steady",best["layout"],600,base,meta,profile,env)
    save(w/"result.json",dict(layouts=results,steady=final,completed=time.time()))
if __name__=="__main__":
    try:main()
    except BaseException as exc:
        save(w/"failure.json",dict(error=type(exc).__name__,detail=str(exc)[-320:],at=time.time()));raise

"""Certify the canonical G4 over a warmed production window and rehearse a complete restore before VM retirement."""
import ast
import fcntl
import hashlib
import importlib
import json
import math
import os
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from controller import c,d,name,out,read,remote,remote_program,root,save

TRAINING_PYTHON = os.path.expanduser(os.environ.get("FORESTCRAFT_PYTHON") or sys.executable)

sys.path[:0]=[str(d.parent/"hardware"),str(root/"tools/colab")]
from window import analyze,native
from sync_forestcraft import sync_once
run=out.parents[1]

def force_sync():
    sync_once(name,run,force=True,control_socket=c/(name+".sock"))

def cold(generation_floor, expected_cores=None, bounded=False):
    venv=TRAINING_PYTHON;recover=c/"recover-primary"
    check=read(d/"handoff-choice.json");release=read(d/("memory-runtime.json" if bounded else "production-runtime.json"))
    if bounded:check.update(release=release["manifest"]["bundle"],runtime_stage=release["runtime_stage"])
    lock=(d/"cold-test.lock").open("a");fcntl.flock(lock,fcntl.LOCK_EX)
    force_sync()
    for _ in range(8):
        subprocess.run([venv,str(c/"freeze-recovery.py")],cwd=c,check=True,timeout=180)
        generation=read(run.parent/".forestcraft_recovery/current/recovery.json")
        if generation["version"]>generation_floor and generation["runtime_release"]==check["release"]:break
        time.sleep(6);force_sync()
    else:raise RuntimeError("A new restorable generation has not been captured")
    subprocess.run([sys.executable,str(recover/"prepare.py")],cwd=recover,check=True,timeout=150)
    idx=read(recover/"index.json")
    assert idx["version"]>generation_floor and idx["archive_sha256"]==check["release"] and idx["runtime_stage"]==check["runtime_stage"]
    old=(d.parent/"cpu-profile/verify-identity-recovery.py").read_text()
    tree=ast.parse(old);probes=[n.value.value for n in ast.walk(tree) if isinstance(n,ast.Assign) and any(isinstance(k,ast.Name) and k.id=="code" for k in n.targets) and isinstance(n.value,ast.Constant)]
    code,=probes
    with tempfile.TemporaryDirectory(dir=d,prefix="canonical-cold-") as temp:
        path=Path(temp)/"campaign";bundle=Path(release["directory"])/"forestcraft-g4.tar.gz"
        subprocess.run([sys.executable,"-I",str(recover/"restore_tree.py"),str(recover/"index.json"),str(bundle),str(recover/"state.tar"),str(path)],
                       check=True,timeout=200,stdout=subprocess.DEVNULL)
        rt=path/idx["runtime_stage"]/"release";game=rt/"game-v0.114.0"
        env=dict(os.environ,STS2_DOTNET=str(rt/"dotnet/dotnet"),STS2_GAME_DIR=str(game/"game/v0.114.0"),STS2_VOCAB=str(game/"engine/catalog/vocab.txt"),
                 STS2_NO_DOWNSIDE_RELICS=str(game/"engine/catalog/no_downside_relics.txt"),DOTNET_EnableWriteXorExecute="0",DOTNET_TieredPGO="1",
                 OMP_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1")
        result=subprocess.run([venv,"-I","-c",code,str(game/"python"),str(path/"runs/forestcraft"),str(path/"memory-update/train-config.json")],
                              check=True,capture_output=True,env=env,timeout=150)
        proof=json.loads(result.stdout.decode().splitlines()[-1]);assert (proof["version"],proof["steps"],proof["v30_frames"])==(idx["version"],idx["total_steps"],13)
        profile=read(path/"recovery/profile.json");cfg=read(path/"memory-update/train-config.json")
        assert profile["reserved_physical_cores"]==(expected_cores or check["reserve_cores"]) and cfg["local_cpu_actors"]==len(check["cpu_ranks"])
        assert sha_file(path/"learner-gpu-sampler.py")==profile["sampler_sha256"] and (game/"python/sts2rl/affinity.py").is_file()
        proof.update(checkpoint=idx["checkpoint_sha256"],runtime=idx["archive_sha256"],files=read(path/"recovery/restored.json")["runtime"]["files"],
                     reserved_cores=profile["reserved_physical_cores"],shape=[cfg["actors"],cfg["envs_per_actor"]],cpu_ranks=check["cpu_ranks"])
        if bounded:
            assert profile["env"]["STS2_ACTOR_ENGINE_RECYCLE_MIB"]=="520"
            proof["recycle_anon_mib"]=520
            save(out/"bounded-cold-recovery.json",proof)
        else:save(out/("canonical-cold-recovery.json" if expected_cores is None else f"canonical-cold-recovery-{expected_cores}-cores.json"),proof)

def sha_file(path):
    with path.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()

def live_placement(accepted,choice):
    mask=read(out/"cpu-topology.json")
    code=remote_program('''
import collections,psutil,pynvml as nv
p=psutil.Process(pid);assert int((b/"forestcraft-job.pid").read_text())==pid
def masks(proc,expected):
 answer=set()
 for thread in proc.threads():
  try:a=frozenset(os.sched_getaffinity(thread.id))
  except ProcessLookupError:continue
  assert a and a<=set(expected),(proc.pid,thread.id,sorted(a))
  answer.add(tuple(sorted(a)))
 return sorted(answer)
own=masks(p,allowed)
children=p.children(recursive=True);natives=[c for c in children if c.name()=="dotnet" and any(a.endswith("/Sts2Headless.dll") for a in c.cmdline())]
counts=collections.Counter(c.ppid() for c in natives);actors=sorted(i for i,n in counts.items() if n==worlds)
assert len(actors)==num
for c in natives:masks(c,sim)
for a in actors:masks(psutil.Process(a),sim)
evaluators=[c for c in p.children() if c.pid not in actors and any("spawn_main" in a for a in c.cmdline())]
assert evaluators
for parent in evaluators:
 masks(parent,sim)
 for c in parent.children(recursive=True):masks(c,sim)
nv.nvmlInit();gpu=nv.nvmlDeviceGetHandleByIndex(0)
clients={x.pid for x in nv.nvmlDeviceGetComputeRunningProcesses(gpu) if x.usedGpuMemory}
assert pid in clients and len(set(actors)&clients)==num-cpu_count
print(json.dumps(dict(boot=boot,pid=pid,learner_masks=own,sampler_mask=sim,actors=actors,cuda_actor_pids=sorted(set(actors)&clients),
 cpu_actor_pids=sorted(set(actors)-clients),native_simulations=sum(counts[a] for a in actors),evaluation_pids=[c.pid for c in evaluators],
 other_native_evaluation_engines=len(natives)-num*worlds,at=time.time())))
''',pid=accepted["pid"],allowed=mask["reserve"],sim=mask["sampling"],num=choice["shape"][0],worlds=choice["shape"][1],cpu_count=len(choice["cpu_ranks"]))
    for attempt in range(8):
        try:
            record=json.loads(remote(name,code,timeout=40))
            save(out/"canonical-cpu-ownership.json",record)
            return
        except (OSError,RuntimeError,subprocess.SubprocessError):
            if attempt==7:raise
            time.sleep(5)

def main():
    accepted=read(out/"canonical-accepted.json");floor=accepted["boundary"];choice=read(d/"handoff-choice.json")
    expected=[*map(str,range(choice["shape"][0])),"500","501","502","600","601"]
    retired=["100","101","300","301","700","701"]
    label="g4-single-colab-production"
    # Source confirmation across completed updates is recorded separately for each rank.
    while True:
        try:status=analyze(label,[],floor,600,retired)
        except (RuntimeError,OSError,subprocess.SubprocessError,ValueError):
            time.sleep(14);continue
        if status.startswith("COMPLETE"):break
        time.sleep(12)
    field=read(out.parent/"hardware"/(label+".json"));detail=field["window"];totals=field["confirmed_ppo_by_rank"]
    assert all(totals.get(k,0)>0 for k in expected) and not any(totals.get(k,0) for k in retired) and not field["unconfirmed_partial_updates"]
    aud=native(detail["start_version"],node=name)
    assert aud["pid"]==accepted["pid"]
    records=[r for r in aud["records"] if r["version"]<=detail["end_version"]]
    assert len(records)==detail["end_version"]-detail["start_version"]+1
    assert all(sum(row[0] for row in r["ranks"].values())==r["rows"] and r["epochs"]>0 and r["skipped"]==0 for r in records)
    assert all(min(values[1] for r in records for k,values in r["ranks"].items() if k==rank)>floor for rank in expected)
    duration=detail["elapsed_s"];total=sum(totals.values());assert total==detail["steps"] and duration>=600
    all_rows=total/duration;local=sum(totals[str(k)] for k in range(choice["shape"][0]))/duration
    old=read(out/"contemporary-fleet.json");price=read(d/"allocation.json")["marginal_cu_h"];unit=price*1e6/(3600*all_rows)
    report=dict(versions=[detail["start_version"],detail["end_version"]],wall_seconds=duration,committed=total,valid_sps=all_rows,local_sps=local,
                external_sps=all_rows-local,rank_rows=totals,retired_colab_rows=0,stale_fraction=detail["stale_received_fraction"],
                learner_wait=detail["collect_wall_share"],ppo_share=detail["ppo_wall_share"],learner_ppo_median=detail["ppo_median_s"],
                gpu=detail["mean_gpu"],cpu=detail["primary_cpu"],shape=choice["shape"],reserved_physical_cores=choice["reserve_cores"],
                g4_cu_h=price,g4_CU_per_million_global=unit,g4_CU_per_million_local=price*1e6/(3600*local),
                prior_valid_sps=old["whole_sps"],prior_CU_per_million_global=old["actual_colab_CU_per_million_all"],
                effective_speedup=all_rows/old["whole_sps"],colab_cost_per_committed_row_ratio=unit/old["actual_colab_CU_per_million_all"])
    save(out/"canonical-throughput.json",report)
    masks=live_placement(accepted,choice)
    with (run/"log.jsonl").open("rb") as stream:
        stream.seek(max(0,stream.seek(0,2)-12_000_000));stream.readline()
        times=[row["t_ppo"] for raw in stream if raw.endswith(b"\n") for row in [json.loads(raw)] if detail["start_version"]<=row["version"]<=detail["end_version"]]
    assert len(times)==len(records);report["learner_ppo_p95"]=sorted(times)[math.ceil(.95*len(times))-1]
    board=[json.loads(l) for l in (run/"gpu_window.jsonl").read_text().splitlines() if l]
    samples=[s for s in board if s["start"]>=detail["first_time"] and s["end"]<=detail["last_time"] and "peak_learner_gpu_bytes" in s]
    assert samples
    report.update(learner_peak_gib=max(s["peak_learner_gpu_bytes"] for s in samples)/2**30,
                  board_peak_gib=max(s["peak_mib"] for s in samples)/1024,min_available_gib=min(s["min_available_gib"] for s in samples))
    save(out/"canonical-throughput.json",report)
    cold(floor)
    assessment=None
    for _ in range(90):
        rows=[json.loads(l) for l in (run/"eval.jsonl").read_text().splitlines() if l]
        assessment=next((r for r in rows if r["version"]>floor and r["runs"]==r.get("expected_runs") and r["runs"]>=40),None)
        if assessment:break
        time.sleep(10)
    if not assessment:raise RuntimeError("The restored evaluator has not completed a scheduled native assessment")
    save(out/"canonical-evaluation.json",{k:assessment.get(k) for k in ("version","runs","expected_runs","win_rate","stuck","weights","archetype_phase","archetype_epoch","seed_set","floor_mean")})
    print("Verified G4 fleet",report["valid_sps"],report["g4_CU_per_million_global"],"and cold recovery",flush=True)

if __name__=="__main__":main()

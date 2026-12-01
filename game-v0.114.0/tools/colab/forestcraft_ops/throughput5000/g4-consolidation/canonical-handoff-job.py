"""Install an exact fenced source generation on the proven G4 and start its single canonical learner."""
import fcntl
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
from pathlib import Path

w=Path(__file__).resolve().parent
b=Path("/content/sv_rl")
work=b/"throughput5000/g4-primary"

def read(path):return json.loads(path.read_text())
def save(path,obj):
    temp=path.with_suffix(".incoming");temp.write_text(json.dumps(obj,indent=2)+"\n");os.replace(temp,path)
def sha(path):
    with path.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()
def tail(path):
    with path.open("rb") as f:
        f.seek(max(0,f.seek(0,2)-230000));return json.loads(f.read().splitlines()[-1])

def install_run(request, transfer):
    original=b/"runs/forestcraft"
    archive=w/transfer["filename"]
    assert sha(archive)==transfer["sha256"] and archive.stat().st_size==transfer["bytes"]
    hist=w/"migration-history"/request["history"]
    assert read(hist/"receipt.json")["tag"]==request["history"]
    prior=w/"pilot-source-before-handoff"
    scratch=Path(tempfile.mkdtemp(dir=w,prefix="canonical-incoming-"))
    try:
        with tarfile.open(archive) as tf:
            index=json.load(tf.extractfile("run-index.json"));entries=index["files"]
            required={v["sha256"] for v in entries.values() if v["storage"]=="payload"}
            assert set(tf.getnames())=={"run-index.json"}|{"objects/"+h for h in required}
            tf.extractall(scratch,filter="data")
        proof=index["proof"]
        assert (proof["version"],proof["sha256"],proof["boot"])==(transfer["version"],transfer["checkpoint"],request["source_boot"])
        assert index["history"]==request["history"] and index["config_sha"]==request["cfg_sha"] and not proof["course"]["mastered"]
        live=scratch/"run";live.mkdir()
        for name,item in entries.items():
            rel=Path(name);assert not rel.is_absolute() and ".." not in rel.parts
            if item["storage"]=="archived_diagnostic":
                assert name.startswith("nan_batches/")
                continue
            root=hist/"objects" if item["storage"]=="prepositioned" else scratch/"objects"
            source=root/item["sha256"]
            assert source.stat().st_size==item["bytes"] and sha(source)==item["sha256"]
            target=live/rel;target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(source,target)
        last=tail(live/"log.jsonl")
        assert (last["version"],last["total_steps"])==(proof["version"],proof["total_steps"])
        assert read(live/"archetypes_state.json")==proof["course"] and tail(live/"eval.jsonl")["version"]==proof["last_eval"]
        assert sha(live/"latest.pt")==proof["sha256"] and not (live/".eval_pending.json").exists()
        if not prior.exists():
            assert sha(original/"latest.pt")==request["pilot_checkpoint"]
            original.rename(prior)
        if not original.exists():live.rename(original)
        else:assert sha(original/"latest.pt")==proof["sha256"] and tail(original/"log.jsonl")["version"]==proof["version"]
        save(work/"source-index.json",index)
        save(work/"verified-source.json",dict(**proof,files=len(entries),payload=transfer["sha256"],target_boot=request["target_boot"]))
        return proof
    finally:
        shutil.rmtree(scratch)

def setup(request,proof):
    cfgfile=b/"memory-update/train-config.json"
    archive=w/"pilot-config-before-handoff.json"
    if not archive.exists():
        assert sha(cfgfile)==request["cfg_sha"];shutil.copyfile(cfgfile,archive)
    cfg=read(archive)
    assert cfg["rolling_archetypes"] and cfg["nostalgic_cards"] and cfg["full_card_pool"]
    assert cfg["epochs"]==3 and cfg["batch_steps"]==16384 and cfg["minibatch"]==1024 and cfg["bridge_port"]==47321
    assert cfg["bridge_token_file"]==str(b/".bridge-token") and cfg["max_policy_lag"]==6 and cfg["learner_compile"]
    cpu_ranks=request["cpu_ranks"]
    assert cpu_ranks==list(range(request["shape"][0]-len(cpu_ranks),request["shape"][0]))
    cfg.update(actors=request["shape"][0],envs_per_actor=request["shape"][1],local_cpu_actors=len(cpu_ranks),local_cpu_actor_threads=2)
    save(cfgfile,cfg)
    stock=b/"recovery/profile.json"
    saved=w/"pilot-profile-before-handoff.json"
    if not saved.exists():shutil.copyfile(stock,saved)
    old_restore=w/"pilot-restored-before-handoff.json"
    profile=read(saved);meta=read(old_restore if old_restore.is_file() else b/"recovery/restored.json")["generation"];rt=work/"release/game-v0.114.0"
    assert read(work/"manifest.json")["bundle"]==request["release"]
    assert sha(rt/"engine/Sts2Headless/bin/Release/net9.0/Sts2Headless.dll")==request["native_sha"]
    entry=rt/"python/train_defect.py"
    audit=work/"ppo-audit.py"
    shutil.copyfile(b/meta["runtime_stage"]/"ppo-audit.py",audit)
    profile["env"]["TORCHINDUCTOR_CACHE_DIR"]=str(w/"inductor")
    profile["env"].update(STS2_GAME_DIR=str(rt/"game/v0.114.0"),STS2_VOCAB=str(rt/"engine/catalog/vocab.txt"),
                          STS2_NO_DOWNSIDE_RELICS=str(rt/"engine/catalog/no_downside_relics.txt"))
    shutil.copyfile(w/"canonical-gpu-sampler.py",b/"learner-gpu-sampler.py")
    profile["sampler_sha256"]=sha(b/"learner-gpu-sampler.py")
    profile.update(boot=request["target_boot"],gpu_model=request["gpu"],config_sha256=sha(cfgfile),audit_directory=str(work.relative_to(b)),
                   reserved_physical_cores=request["reserve_cores"],argv=[sys.executable,"-I","-u",str(audit),str(entry),"--config",str(cfgfile)])
    profile["running_argv"]=profile["argv"]
    save(stock,profile)
    record=read(b/"recovery/restored.json")
    before=w/"pilot-restored-before-handoff.json"
    if not before.exists():save(before,record)
    record["generation"].update(version=proof["version"],total_steps=proof["total_steps"],checkpoint_sha256=proof["sha256"],
                                state_sha256=read(w/"source-ready.json")["sha256"],runtime_stage=request["runtime_stage"],
                                archive_sha256=request["release"],state_archive_format="verified-cross-machine-handoff")
    record["last_eval_version"]=proof["last_eval"]
    save(b/"recovery/restored.json",record)
    shutil.copyfile(w/"canonical-resume.py",b/"recovery/resume.py")
    save(work/"learner-switch.json",dict(version=proof["version"],total_steps=proof["total_steps"],sha256=proof["sha256"],
         source_boot=proof["boot"],target_boot=request["target_boot"],previous_pid=proof["pid"],release=request["release"],
         config_sha256=profile["config_sha256"],curriculum_sha256=sha(b/"runs/forestcraft/archetypes_state.json"),phase=proof["course"]["phase"],
         epoch=proof["course"]["epoch"],last_eval_version=proof["last_eval"],time=time.time()))
    save(work/"checkpoint-file.json",dict(version=proof["version"],total_steps=proof["total_steps"],sha256=proof["sha256"],net=proof["model"],
         adam=proof["optimizer"],muon=proof["muon"],ema=proof["ema"],obs_format=30))
    save(work/"course-at-handoff.json",proof["course"])
    return profile

def main():
    global work
    req=read(w/"handoff-request.json")
    work=b/req["runtime_stage"]
    assert work.parent==b/"throughput5000" and work.name.startswith("native-") and work.is_dir()
    guard=(w/"canonical-owner.lock").open("a");fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
    assert Path("/proc/sys/kernel/random/boot_id").read_text().strip()==req["target_boot"] and Path("/proc/self/cgroup").read_text().strip()=="0::/"
    begin=time.monotonic()
    while not (w/"launch-permit.json").exists():
        if (w/"handoff-cancelled.json").is_file():return
        if time.monotonic()-begin>1900:raise TimeoutError("The G4 did not receive a fenced source generation")
        time.sleep(2)
    ready=read(w/"source-ready.json");permit=read(w/"launch-permit.json")
    assert (ready["version"],ready["checkpoint"],ready["boot"])==(permit["version"],permit["checkpoint"],req["source_boot"])
    assert permit["transaction"]==req["transaction"] and ready["sha256"]==permit["payload"] and permit["source_stopped"]
    assert not (b/"forestcraft-job.pid").exists()
    assert len(bytes.fromhex((b/".bridge-token").read_text().strip()))==32
    proof=install_run(req,ready);profile=setup(req,proof)
    with (work/"resume.log").open("ab") as log:
        p=subprocess.Popen([sys.executable,"-I","-u",str(b/"recovery/resume.py")],cwd=b,stdin=subprocess.DEVNULL,
                           stdout=log,stderr=log,start_new_session=True)
    save(w/"canonical-start.json",dict(pid=p.pid,version=proof["version"],checkpoint=proof["sha256"],boot=req["target_boot"],
         config_sha256=profile["config_sha256"],shape=req["shape"],cpu_ranks=req["cpu_ranks"],at=time.time()))
    deadline=time.monotonic()+480
    while time.monotonic()<deadline:
        if p.poll() is not None:raise RuntimeError("The canonical G4 learner stopped during startup")
        if (work/"loaded-checkpoint.json").is_file():
            loaded=read(work/"loaded-checkpoint.json")
            assert loaded["version"]==proof["version"] and loaded["total_steps"]==proof["total_steps"]
            assert all(loaded[k] for k in ("model_equal","optimizer_state_equal","muon_equal","ema_equal"))
            save(w/"canonical-loaded.json",loaded)
            break
        time.sleep(2)
    else:raise TimeoutError("No G4 optimizer restoration receipt")
    # Stay accountable during the routing and source-acceptance stage until the coordinator owns the new generation.
    while not (w/"canonical-accepted.json").is_file():
        if p.poll() is not None:raise RuntimeError("The canonical learner exited before its source check")
        if time.monotonic()-begin>2800:raise TimeoutError("The local coordinator has not acknowledged canonical ownership")
        time.sleep(4)

if __name__=="__main__":
    try:main()
    except BaseException as exc:
        save(w/"handoff-failure.json",dict(error=type(exc).__name__,detail=str(exc)[-450:],at=time.time()))
        raise

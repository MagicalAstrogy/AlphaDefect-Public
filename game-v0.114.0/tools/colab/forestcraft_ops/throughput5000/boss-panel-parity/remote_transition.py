"""Exercise the deployed learner and remote collector across a local, isolated boss-stage transition."""
from collections import Counter
import gzip
import hashlib
import io
import json
import os
from pathlib import Path
import secrets
import signal
import socket
import subprocess
import sys
import tempfile
import time

PROJECT_ROOT = Path(
    os.environ.get("FORESTCRAFT_PROJECT_ROOT") or Path(__file__).resolve().parents[5]
).expanduser().resolve()

here=Path(__file__).resolve().parent
run=PROJECT_ROOT / "python/runs/forestcraft_colab"
g4=json.loads((here/"g4-release.json").read_bytes())
tpu=json.loads((here/"tpu-release.json").read_bytes())
master=Path(g4["directory"])/"extracted"
donor=Path(tpu["directory"])/"verified"/tpu["bundle"][:12]
project="game-v0.114.0"
rel=Path("engine/Sts2Headless/bin/Release/net9.0/Sts2Headless.dll")
root=here/"remote-transition"
root.mkdir(exist_ok=True,mode=0o700)


def sha(file):
    with file.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()


def save(file,x):
    tmp=file.with_suffix(".next");tmp.write_text(json.dumps(x,indent=2)+"\n");os.replace(tmp,file)


def env(image):
    game=image/project
    return dict(os.environ,STS2_DOTNET=str(image/"dotnet/dotnet"),STS2_DLL=str(game/rel),STS2_GAME_DIR=str(game/"game/v0.114.0"),
        STS2_VOCAB=str(game/"engine/catalog/vocab.txt"),STS2_NO_DOWNSIDE_RELICS=str(game/"engine/catalog/no_downside_relics.txt"),
        DOTNET_EnableWriteXorExecute="0",DOTNET_TieredPGO="1",OMP_NUM_THREADS="1",MKL_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",
        MALLOC_ARENA_MAX="2",PYTHONDONTWRITEBYTECODE="1")


def learner(work):
    sys.path.insert(0,str(master/project/"python"))
    import torch
    from sts2rl import bridge, train
    vocabulary=(master/project/"engine/catalog/vocab.txt").read_text().splitlines()
    Boss="ENCOUNTER.SHADOWVERSEBYDMOD_ENCOUNTER_DOWNFALL_"
    native_ids={i for i,k in enumerate(vocabulary) if k.startswith(Boss)}
    arch_ids={i:k for i,k in enumerate(vocabulary) if k.startswith("ARCHETYPE:")}
    assert len(native_ids)==20
    original=bridge.BridgeServer
    class ObservedBridge(original):
        def __init__(self,bind,port,token,put,weights_path,**kw):
            def note(item):
                _,rank,traj=item
                rag=traj["ragged"]
                actual={vocabulary[int(i)] for i in rag.header[:,16:18].flat if int(i) in native_ids}
                archetypes=sorted({arch_ids[int(i)] for i in rag.tok_ints[:,1] if int(i) in arch_ids})
                message=dict(rank=rank,steps=len(rag.header),boss=bool(traj.get("shadowverse_bosses")),
                    mode=int(traj["mode"]),native_bosses=sorted(actual),archetypes=archetypes,
                    version=int(traj["version"]),received=time.time())
                with (work/"intake.jsonl").open("a") as f:f.write(json.dumps(message,separators=(",",":"))+"\n")
                put(item)
            super().__init__(bind,port,token,note,weights_path,**kw)
        def set_version(self,version,wire=None):
            super().set_version(version,wire)
            assert wire is not None
            with (work/"publications.jsonl").open("a") as f:
                f.write(json.dumps(dict(version=version,sha256=hashlib.sha256(wire).hexdigest()))+"\n")
            if (work/"source-on-wire.json").is_file() or not (work/"learner/standard_mastered.pt").is_file():return
            publication=torch.load(io.BytesIO(wire),map_location="cpu",weights_only=False)
            if not publication.get("boss_stage"):return
            file=work/"learner/standard_mastered.pt"
            source=torch.load(file,map_location="cpu",weights_only=True)
            assert publication["state"].keys()==source.keys()
            assert all(torch.equal(source[k],v) for k,v in publication["state"].items())
            assert publication["boss_stage"]["sha256"]==sha(file) and "ema_state" not in publication
            save(work/"source-on-wire.json",dict(version=version,sha256=sha(file),equal_tensors=len(source)))
    bridge.BridgeServer=ObservedBridge
    train.main(["--config",str(work/"config.json")])


def records(path):
    if not path.exists():return []
    with path.open("rb") as f:return [json.loads(l) for l in f if l.endswith(b"\n")]


def coverage(rows):
    sets={tuple(r["archetypes"]) for r in rows}
    assert sets and all(len(keys)==4 and len(set(keys))==4 for keys in sets)
    return dict(packets=len(rows),combinations=len(sets),archetypes=len(set().union(*sets)))


def trial():
    sys.path.insert(0,str(master/project/"python"))
    import torch
    from sts2rl.archetypes import ensure_archetype_state, PHASE_ALL_UNLOCKED, PHASE_SHADOWVERSE_BOSSES
    from sts2rl.config import TrainConfig
    assert sha(master/project/rel)==sha(donor/project/rel)==g4["native"]==tpu["native"]
    cfg=TrainConfig.for_character("FORESTCRAFT")
    work=Path(tempfile.mkdtemp(dir=root,prefix="trial-"));real=work/"learner";remote=work/"collector"
    real.mkdir();remote.mkdir();cfg.run_dir=str(real)
    cfg.shadowverse_boss_curriculum=True;cfg.actors=0;cfg.envs_per_actor=2
    cfg.learner_device=cfg.actor_device="cpu";cfg.learner_threads=cfg.actor_threads=1
    cfg.batch_steps=64;cfg.minibatch=32;cfg.total_steps=1600;cfg.epochs=1
    cfg.eval_runs=cfg.eval_envs=0;cfg.save_every=1;cfg.run_fraction=.5;cfg.boss_fraction=1.
    cfg.run_segment_steps=16;cfg.ema_decay=.97;cfg.optimizer="muon";cfg.seed=41918
    cfg.model.d=32;cfg.model.heads=4;cfg.model.layers=1
    with socket.socket() as bridge_socket,socket.socket() as weight_socket:
        bridge_socket.bind(("127.0.0.1",0));cfg.bridge_port=bridge_socket.getsockname()[1]
        weight_socket.bind(("127.0.0.1",0));weight_port=weight_socket.getsockname()[1]
    cfg.bridge_bind="127.0.0.1";cfg.bridge_actor_weights_only=True
    key=work/"test-token";key.write_text(secrets.token_hex(32));key.chmod(0o600);cfg.bridge_token_file=str(key)
    config=work/"config.json";save(config,cfg.to_dict())
    st=ensure_archetype_state(real,cfg)
    st.update(phase=PHASE_ALL_UNLOCKED,epoch=7,locked=[],active=st["all_archetypes"],retired=st["all_archetypes"],focus=st["all_archetypes"][-4:])
    save(real/"archetypes_state.json",st)
    save(root/"active.json",dict(work=str(work),time=time.time(),local=True,standard_result_fixture=True))
    jobs=[]
    try:
        for label,cmd,image in (
            ("learner",[sys.executable,"-I",str(Path(__file__).resolve()),"learner",str(work)],master),
            ("weight-source",[sys.executable,"-I","-u",str(master/project/"tools/remote/collector_relay.py"),
                "--upstream-port",str(cfg.bridge_port),"--listen-port",str(weight_port),"--token-file",str(key),
                "--cache-dir",str(work/"weight-history")],master),
            ("collector",[sys.executable,"-I",str(donor/project/"tools/remote/remote_actors.py"),"--config",str(config),
                "--host","127.0.0.1","--port",str(cfg.bridge_port),"--token-file",str(key),"--rank0","901",
                "--actors","1","--envs","2","--actor-threads","1","--device","cpu","--weights",str(remote/"actor.pt"),
                "--run-dir",str(remote),"--weight-deltas","--weight-port",str(weight_port),"--weight-codec","zstd"],donor)):
            with (work/(label+".log")).open("wb") as log:
                job=subprocess.Popen(cmd,env=env(image),stdout=log,stderr=subprocess.STDOUT,cwd=str(work),start_new_session=True)
            jobs.append(job)
        limit=time.monotonic()+700
        while not (real/"standard_mastered.pt").exists():
            if time.monotonic()>=limit or any(p.poll() is not None for p in jobs):raise RuntimeError("Early stop before the test transition")
            seen=records(real/"log.jsonl")
            if len(seen)>=2 and any(r["remote_used"]>0 and r["epochs"]>0 for r in seen[1:]):
                ck=torch.load(real/"latest.pt",map_location="cpu",mmap=True,weights_only=False)
                assert ck["version"]>=2 and "boss_stage" not in ck
                state={k:ck["ema"].get(k,v).to(v.dtype) for k,v in ck["state"].items()}
                file=real/"standard_mastered.pt";tmp=file.with_suffix(".part");torch.save(state,tmp);os.replace(tmp,file)
                # Only this isolated course document stands in for the ordinary mastery evaluator.
                # Both stages' native game data, weights, remote process, and PPO updates are real.
                st=json.loads((real/"archetypes_state.json").read_bytes())
                st.update(phase=PHASE_SHADOWVERSE_BOSSES,epoch=8,eval_cursor=0,mastery_streak=0,mastered=False,
                          standard_mastered_version=ck["version"],standard_snapshot_sha256=sha(file))
                save(real/"archetypes_state.json",st)
                break
            time.sleep(.25)
        jobs[0].wait(timeout=max(1,limit-time.monotonic()))
        if jobs[0].returncode:raise RuntimeError("Local learner exited unsuccessfully")
        intake=records(work/"intake.jsonl");metrics=records(real/"log.jsonl")
        fact=json.loads((real/"boss_stage_start.json").read_bytes())
        wire=json.loads((work/"source-on-wire.json").read_bytes())
        after=[r for r in metrics if r["version"]>fact["first_policy_version"]]
        assert len(after)>=3 and all(r["remote_used"]>0 and r["epochs"]>0 and not r["nan_skipped"] for r in after)
        assert all(set(r["rank_lag"])=={"901"} for r in after)
        assert all(r["rank"]==901 for r in intake)
        ordinary=[r for r in intake if not r["boss"]];new=[r for r in intake if r["boss"]]
        assert ordinary and new and not any(r["native_bosses"] for r in ordinary)
        assert all(r["native_bosses"] for r in new)
        cf=json.loads((remote/"archetypes_state.json").read_bytes())
        assert cf["phase"]==PHASE_SHADOWVERSE_BOSSES and cf["standard_snapshot_sha256"]==wire["sha256"]==fact["sha256"]
        # The donor completed an atomic download. Pin one inode while reading its
        # version and digest, even if another publication arrives at this moment.
        installed=work/"installed-actor.pt";os.link(remote/"actor.pt",installed)
        remote_blob=torch.load(installed,map_location="cpu",weights_only=False,mmap=True)
        publications=records(work/"publications.jsonl")
        actor_digest=sha(installed)
        assert any(p["version"]==remote_blob["version"] and p["sha256"]==actor_digest for p in publications)
        assert remote_blob["boss_stage"]["sha256"]==wire["sha256"]
        ck=torch.load(real/"latest.pt",map_location="cpu",weights_only=False,mmap=True)
        file=real/"standard_mastered.pt";src=torch.load(file,map_location="cpu",weights_only=True,mmap=True)
        assert not (real/"mastered.pt").exists() and ck["boss_stage"]["sha256"]==sha(file) and ck["version"]==after[-1]["version"]
        changed=sum(not torch.equal(src[k],v) for k,v in ck["state"].items());assert changed>0
        mode_steps=Counter()
        for r in new:mode_steps[str(r["mode"])]+=r["steps"]
        result=dict(isolated=True,standard_mastery_fixture=True,hardware="Workstation CPU with a learner, a weight server, and one remote actor running two native games",release=g4["bundle"],collector=tpu["bundle"],
           native=g4["native"],width=cfg.model.d,source=wire,rank=901,optimizer_updates=len(after),
           committed_remote_steps=sum(r["remote_used"] for r in after),per_update=[[r["version"],r["epochs"],r["remote_used"]] for r in after],
           source_ordinary_packets=len(ordinary),received_boss_packets=len(new),stage_received_mode_steps=mode_steps,
           received_archetype_coverage=dict(ordinary=coverage(ordinary),bosses=coverage(new)),
           intake_sha256=sha(work/"intake.jsonl"),
           installed_actor=dict(version=remote_blob["version"],sha256=actor_digest,matched_weight_server=True),
           native_encounters=sorted({b for r in new for b in r["native_bosses"]}),collector_phase=cf["phase"],
           source_hash_after=sha(file),updated_tensors=changed,production_modified=False,at=time.time())
        save(root/"verified.json",result)
        report=run/"performance_5000/boss-panel-parity"
        archive=report/"remote-transition-intake.jsonl.gz"
        compressed=archive.with_suffix(".part")
        compressed.write_bytes(gzip.compress((work/"intake.jsonl").read_bytes(),mtime=0))
        os.replace(compressed,archive)
        save(report/"remote-transition.json",result)
    finally:
        for job in reversed(jobs):
            if job.poll() is None:
                os.killpg(job.pid,signal.SIGTERM)
                try:job.wait(22)
                except subprocess.TimeoutExpired:os.killpg(job.pid,signal.SIGKILL);job.wait(10)
        key.unlink(missing_ok=True)


if __name__=="__main__":
    if sys.argv[1:2]==["learner"]:learner(Path(sys.argv[2]))
    else:trial()

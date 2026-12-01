"""Verify partial warmup cold restoration and the final scheduled rate with real Forestcraft PPO."""
import json
import os
from pathlib import Path
import shutil
import sys
import time

root = Path(__file__).resolve().parent
sys.path.insert(0, str(root.parent / "shadowverse-bosses"))
from package_course import here as course, package, read, run, save, sha

release = read(course / "g4-release.json")
image = package.tree("g4", release)
game = image / "game-v0.114.0"
candidate = root / "candidate"
source = course / "smoke-mixed-run"

def train(mode):
    base = root / mode
    scratch = base / "run"
    scratch.mkdir(parents=True)
    observer = base / "audit"
    observer.mkdir()
    for name in ("engine", "game", "tools"):
        ref = candidate / name
        if not ref.exists():
            ref.symlink_to(game / name, target_is_directory=True)
    for name in ("latest.pt", "boss_stage_start.json", "archetypes_state.json", "standard_mastered.pt"):
        os.link(source / name, scratch / name)
    version = read(source/"status.json")["version"]
    save(observer / "learner-switch.json", {"version": version})
    shutil.copy2(course/"ppo-audit.py", observer/"ppo-audit.py")
    config = read(course/"transition-smoke-mixed-config.json")
    config.update(run_dir=str(scratch), total_steps=720, prefetch_steps=.25)
    if mode == "shorter":
        config["opt_warmup"] = 7
    cfg = base / "configuration.json"
    save(cfg, config)
    env = dict(os.environ, STS2_DOTNET=str(image/"dotnet/dotnet"), STS2_DLL=str(game/"engine/Sts2Headless/bin/Release/net9.0/Sts2Headless.dll"),
               STS2_GAME_DIR=str(game/"game/v0.114.0"), STS2_VOCAB=str(game/"engine/catalog/vocab.txt"),
               STS2_NO_DOWNSIDE_RELICS=str(game/"engine/catalog/no_downside_relics.txt"), DOTNET_EnableWriteXorExecute="0",
               DOTNET_TieredPGO="1", MALLOC_ARENA_MAX="2", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
    os.chdir(candidate)
    os.execve(sys.executable,[sys.executable,"-I","-u",str(observer/"ppo-audit.py"),str(candidate/"python/train_defect.py"),"--config",str(cfg)],env)

def verify():
    import math
    import torch
    from types import SimpleNamespace
    sys.path.insert(0,str(candidate/"python"))
    from sts2rl.config import TrainConfig
    from sts2rl.train import restore_boss_warmup
    ck = torch.load(source/"latest.pt",map_location="cpu",mmap=True,weights_only=False)
    assert ck["boss_warmup_left"] == 46 and ck["config"]["opt_warmup"] == 50
    cfg = TrainConfig.from_args(["--config",str(course/"transition-smoke-mixed-config.json")])
    cfg.opt_warmup = 0
    assert restore_boss_warmup(cfg,ck,SimpleNamespace(param_groups=[]),None)==0
    results = {}
    for mode in ("resume","shorter"):
        base=root/mode
        log=[json.loads(s) for s in (base/"run/log.jsonl").read_text().splitlines()]
        obs=[json.loads(s) for s in (base/"audit/ppo-ranks.jsonl").read_text().splitlines()]
        loaded = read(base/"audit/loaded-checkpoint.json")
        assert not (base/"audit/audit-errors.jsonl").exists() and len(obs)==len(log)>=4
        assert all(a["version"]==b["version"] and a["rows"]==a["ranks"]["0"]["used"]>0 for a,b in zip(obs,log))
        if mode=="resume":
            assert all(loaded[k] for k in ("model_equal","optimizer_equal","optimizer_state_equal","muon_equal","ema_equal"))
        last=torch.load(base/"run/latest.pt",map_location="cpu",mmap=True,weights_only=False)
        size=50 if mode=="resume" else 7
        elapsed=50-ck["boss_warmup_left"]
        for i,row in enumerate(log,1):
            target=cfg.lr*(.1+.9*min(elapsed+i,size)/size)
            # Learner logs store rounded values. The full-precision saved optimizers are checked below.
            assert row["muon_lr"]==round(target,4), (mode,row["muon_lr"],target)
        remaining=max(0,size-elapsed-len(log))
        final_rate=cfg.lr*(.1+.9*min(elapsed+len(log),size)/size)
        assert last["boss_warmup_left"]==remaining
        assert all(math.isclose(g["lr"],final_rate,abs_tol=1e-15) for g in last["opt"]["param_groups"])
        assert math.isclose(last["muon"]["lr"],final_rate,abs_tol=1e-15)
        results[mode]=dict(loaded=loaded,updates=len(log),rows=sum(a["rows"] for a in obs),
            first_rate=log[0]["muon_lr"],last_rate=last["muon"]["lr"],remaining=remaining)
    doc=dict(ordinary_parent=release["bundle"],parent_train=sha(game/"python/sts2rl/train.py"),
             revised_train=sha(candidate/"python/sts2rl/train.py"), native=release["native"], source=sha(source/"latest.pt"),
             phase="shadowverse_bosses",results=results,zero_duration_verified=True,at=time.time())
    save(root/"validated.json",doc)
    save(run/"performance_5000/boss-optimizer-resume/validated.json",doc)

if __name__ == "__main__":
    if sys.argv[1]=="verify":verify()
    else:train(sys.argv[1])

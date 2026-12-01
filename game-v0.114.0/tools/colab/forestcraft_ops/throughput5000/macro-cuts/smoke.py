"""Run the normal native full-game PPO entry and reconcile selected rows at each update."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

PROJECT_ROOT = Path(
    os.environ.get("FORESTCRAFT_PROJECT_ROOT") or Path(__file__).resolve().parents[5]
).expanduser().resolve()

here = Path(__file__).resolve().parent
root = PROJECT_ROOT
pred = json.loads((here.parent / "puppet-revival/g4-release.json").read_text())
image = Path(pred["directory"]) / "extracted"
game = image / "game-v0.114.0"
env = dict(os.environ, STS2_GAME_DIR=str(game/"game/v0.114.0"), STS2_DOTNET=str(image/"dotnet/dotnet"),
           STS2_DLL=str(game/"engine/Sts2Headless/bin/Release/net9.0/Sts2Headless.dll"),
           STS2_VOCAB=str(game/"engine/catalog/vocab.txt"),
           STS2_NO_DOWNSIDE_RELICS=str(game/"engine/catalog/no_downside_relics.txt"),
           DOTNET_EnableWriteXorExecute="0", DOTNET_TieredPGO="1", OPENBLAS_NUM_THREADS="1",
           OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
sys.path.insert(0, str(root / "python"))
from sts2rl.config import TrainConfig

with tempfile.TemporaryDirectory(dir=here) as tmp:
    temp = Path(tmp)
    cfg = TrainConfig.for_character("FORESTCRAFT")
    cfg.model.d, cfg.model.layers, cfg.model.heads = 32, 1, 2
    cfg.actor_device = cfg.learner_device = "cpu"
    cfg.actors = cfg.envs_per_actor = cfg.actor_threads = 1
    cfg.learner_threads = 2
    cfg.learner_compile = cfg.learner_fast = cfg.learner_bf16 = False
    cfg.minibatch, cfg.batch_steps, cfg.grad_accum, cfg.epochs = 64, 128, 1, 1
    cfg.eval_runs = cfg.eval_envs = cfg.eval_workers = cfg.eval_combats = cfg.bridge_port = 0
    cfg.seed, cfg.run_dir = 514831, str(temp / "run")
    cfg.run_fraction, cfg.run_segment_steps, cfg.macro_defer_lag = 1., 8, 2
    cfg.macro_cross_segment = cfg.macro_release_at_cut = True
    production = json.loads((image/pred["config_member"]).read_text())
    cfg.explore_probs = production["explore_probs"]
    cfg.explore_offpolicy = production["explore_offpolicy"]
    assert cfg.explore_probs["card_reward"] > 0
    cfg.total_steps, cfg.save_every, cfg.checkpoint_write_ahead = 4000, 5, 2
    settings = temp / "config.json"
    settings.write_text(json.dumps(cfg.to_dict()))
    with (here / "smoke.log").open("w") as log:
        subprocess.run([sys.executable, "-I", "-u", str(root/"python/train_defect.py"), "--config", str(settings)],
                       cwd=root, env=env, stdout=log, stderr=subprocess.STDOUT, check=True, timeout=480)
    logs = [json.loads(line) for line in (temp/"run/log.jsonl").read_text().splitlines()]
    cut = actual = held = 0
    for r in logs:
        assert r["epochs"] > 0 and not r["nan_skipped"]
        assert r["macro_deferred"] == sum(a[1] for groups in r["macro_terminal_intake"].values() for a in groups)
        cut += sum(a[1] for a in r["macro_terminal_intake"].get("cut_prefix", []))
        for groups in r["macro_cut_intake"].values():
            for total, used, late, games, empty, late_empty in groups:
                assert 0 <= late <= used <= total and 0 <= empty <= late_empty <= games
                actual += used
                held += late
    assert cut > 0 and actual >= held > 0
    doc = dict(updates=len(logs), steps=logs[-1]["total_steps"], prefix_rows=cut, completed_rows_used=actual,
               completed_eligible_if_held=held, lag_cap=cfg.macro_defer_lag, run_segment_steps=cfg.run_segment_steps,
               explore_probs=cfg.explore_probs, native=pred["native"], at=time.time())
    (here/"smoke.json").write_text(json.dumps(doc, indent=2)+"\n")
    print(json.dumps(doc))

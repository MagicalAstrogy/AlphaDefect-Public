import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

d=Path(__file__).resolve().parent
c=d.parent
package=d/"extracted/game-v0.114.0"
py=c/"local-tools/forest-rl-venv/bin/python"
old=Path(os.environ["FORESTCRAFT_SMOKE_RUN"]).expanduser().resolve()
with tempfile.TemporaryDirectory(dir=d,prefix="smoke-") as tmp:
    tmp=Path(tmp)
    run=tmp/"run"
    run.mkdir()
    for name in ("latest.pt","archetypes_state.json","status.json","config.json"):
        shutil.copyfile(old/name,run/name)
    cfg=json.loads((run/"config.json").read_text())
    start=json.loads((run/"status.json").read_text())
    cfg.update(run_dir=str(run),eval_runs=0,eval_combats=0,eval_workers=0,actors=1,envs_per_actor=2,
               actor_threads=1,learner_threads=1,prefetch_steps=1.0,total_steps=start["total_steps"]+1,
               run_fraction=0.5,run_segment_steps=24,macro_cross_segment=True,ema_decay=0.995,save_every=1)
    env=dict(os.environ,STS2_DOTNET=str(d/"extracted/dotnet/dotnet"),STS2_GAME_DIR=str(package/"game/v0.114.0"),
             OMP_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1")
    inp=tmp/"input.json"
    inp.write_text(json.dumps(cfg))
    entry=package/"python/train_defect.py"
    def train(argv,out):
        with (d/out).open("w") as f:
            subprocess.run([str(py),"-I","-u",*map(str,argv),"--config",str(inp)],cwd=package,env=env,stdout=f,stderr=subprocess.STDOUT,check=True,timeout=200)
    train([entry],"smoke-init.log")
    before=json.loads((run/"status.json").read_text())
    (tmp/"learner-switch.json").write_text(json.dumps({"version":before["version"]}))
    cfg["total_steps"]=before["total_steps"]+500
    inp.write_text(json.dumps(cfg))
    wrapper=tmp/"ppo-audit.py";shutil.copyfile(d/"ppo-audit.py",wrapper)
    train([wrapper,entry],"smoke-observer.log")
    assert not (tmp/"audit-errors.jsonl").is_file(),(tmp/"audit-errors.jsonl").read_text()
    loaded=json.loads((tmp/"loaded-checkpoint.json").read_text())
    assert all(loaded[k] for k in ("model_equal","optimizer_state_equal","ema_equal")),loaded
    recorded=[json.loads(l) for l in (tmp/"ppo-ranks.jsonl").read_text().splitlines()]
    native={r["version"]:r for r in (json.loads(l) for l in (run/"log.jsonl").read_text().splitlines())}
    assert len(recorded)>=2
    for r in recorded:
        v=r["version"]
        assert r["nan_skipped"]==0 and r["epochs"]>=1
        assert r["rows"]==native[v]["total_steps"]-native[v-1]["total_steps"]==r["ranks"]["0"]["used"]
    assert any(r["ranks"]["0"]["post_switch"]>0 for r in recorded)
    proof=dict(loaded=loaded,updates=recorded)
    (d/"audit-smoke.json").write_text(json.dumps(proof,indent=2)+"\n")
    print(loaded,len(recorded),"real PPO updates")

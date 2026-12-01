"""Exercise exact optimizer-row recording through both learner publication call paths."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys

from package_course import here, prior, read, record, run, sha
from resume_smoke import img, p

observer = here / "ppo-audit.py"
work = here / "observer-smoke"
audit = work / "audit"

def prepare():
    source_copy = run / "native_updates" / read(prior/"g4-release.json")["package"] / "ppo-audit.py"
    source = source_copy.read_text()
    old = "            values = sys._getframe(1).f_locals"
    replacement = """            frame = sys._getframe(1)
            while frame is not None and frame.f_code is not train.main.__code__:
                frame = frame.f_back
            if frame is None:
                raise ValueError("Weight publication has no enclosing learner update")
            values = frame.f_locals"""
    assert source.count(old) == 1
    data = source.replace(old, replacement).encode()
    compile(data, str(observer), "exec")
    if observer.exists(): assert observer.read_bytes() == data
    else: observer.write_bytes(data)
    return sha(source_copy), sha(observer)

def start():
    prepare()
    scratch = work / "run"
    scratch.mkdir(parents=True)
    audit.mkdir()
    source = here / ("smoke-mixed-stable-run" if work.name=="observer-stable-smoke" else "smoke-mixed-run")
    for name in ("latest.pt", "boss_stage_start.json", "archetypes_state.json", "standard_mastered.pt"):
        os.link(source / name, scratch / name)
    version = read(source / "status.json")["version"]
    (audit / "learner-switch.json").write_text(json.dumps(dict(version=version)))
    shutil.copyfile(observer, audit / observer.name)
    cfg = read(here / ("transition-smoke-stable-config.json" if work.name=="observer-stable-smoke" else "transition-smoke-mixed-config.json"))
    cfg.update(run_dir=str(scratch), total_steps=640, prefetch_steps=.25)
    path = work / "config.json"
    path.write_text(json.dumps(cfg))
    env = dict(os.environ, STS2_DOTNET=str(img/"dotnet/dotnet"), STS2_DLL=str(p/"engine/Sts2Headless/bin/Release/net9.0/Sts2Headless.dll"),
               STS2_GAME_DIR=str(p/"game/v0.114.0"),STS2_VOCAB=str(p/"engine/catalog/vocab.txt"),
               STS2_NO_DOWNSIDE_RELICS=str(p/"engine/catalog/no_downside_relics.txt"), DOTNET_EnableWriteXorExecute="0",
               DOTNET_TieredPGO="1", MALLOC_ARENA_MAX="2", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
    os.chdir(p)
    os.execve(sys.executable,[sys.executable,"-I","-u",str(audit/observer.name),str(p/"python/train_defect.py"),"--config",str(path)],env)

def verify():
    before, after = prepare()
    logs = {r["version"]:r for r in (json.loads(x) for x in (work/"run/log.jsonl").read_text().splitlines())}
    rows = [json.loads(x) for x in (audit/"ppo-ranks.jsonl").read_text().splitlines()]
    assert set(logs) == {r["version"] for r in rows} and len(rows)>=3 and not (audit/"audit-errors.jsonl").exists()
    assert all(r["total_steps"]==logs[r["version"]]["total_steps"] and r["epochs"]==1 and not r["nan_skipped"]
               and r["rows"]==r["ranks"]["0"]["used"]>0 for r in rows)
    load=read(audit/"loaded-checkpoint.json")
    assert all(load[k] for k in ("model_equal","optimizer_equal","ema_equal","muon_equal"))
    record("observer-revision",dict(parent_release=read(here/"g4-release.json")["bundle"],parent=before,
           candidate=after,isolated=True,rows=sum(r["rows"] for r in rows),commits=sorted(logs),
           optimizer_restore=load,filename=observer.name))

if __name__=="__main__":
    if sys.argv[1:] in (["stable"],["verify"]):
        work=here/"observer-stable-smoke"
        audit=work/"audit"
    (verify if sys.argv[1:]==["verify"] else start)()

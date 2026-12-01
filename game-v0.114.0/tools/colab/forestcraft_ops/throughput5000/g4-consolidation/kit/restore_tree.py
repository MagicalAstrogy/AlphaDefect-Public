"""Restore a verified campaign generation into an empty directory. The caller owns the new VM."""
import argparse
import hashlib
import json
import os
import shutil
import tarfile
import tempfile
import time
from pathlib import Path


def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def load(p):
    return json.loads(p.read_text())


def restore(index, runtime, state, destination):
    info = load(index)
    receipt = Path("recovery/restored.json")
    if (destination / receipt).is_file() and load(destination / receipt)["generation"] == info:
        return load(destination / receipt)
    if destination.exists() and (not destination.is_dir() or any(destination.iterdir())):
        raise ValueError("Destination already contains a runtime")
    if sha(runtime) != info["archive_sha256"] or sha(state) != info["state_sha256"]:
        raise ValueError("Archive digest differs from the recovery index")
    destination.parent.mkdir(exist_ok=True, parents=True)
    stage = Path(tempfile.mkdtemp(dir=destination.parent, prefix=".forestcraft-restore-"))
    try:
        with tarfile.open(state) as tf:
            tf.extractall(stage, filter="data")
        work = stage / info["runtime_stage"]
        release = work / "release"
        release.mkdir()
        with tarfile.open(runtime) as tf:
            tf.extractall(release, filter="data")
        expected = load(stage / "recovery/runtime-files.json")
        for name, (digest, mode) in expected.items():
            p = release / name
            if sha(p) != digest or (p.stat().st_mode & 0o111) != (mode & 0o111):
                raise ValueError(f"Runtime member differs: {name}")
        run = stage / "runs/forestcraft"
        config = stage / "memory-update/train-config.json"
        profile = load(stage / "recovery/profile.json")
        assert profile["tag"] == info["campaign"] and sha(config) == profile["config_sha256"]
        assert sha(run / "latest.pt") == info["checkpoint_sha256"]
        assert sha(stage / "learner-gpu-sampler.py") == profile["sampler_sha256"]
        status = load(run / "status.json")
        assert (status["version"], status["total_steps"]) == (info["version"], info["total_steps"])
        assert load(work / "manifest.json")["bundle"] == info["archive_sha256"]
        assert not load(run / "archetypes_state.json")["mastered"]
        with (run / "log.jsonl").open("rb") as f:
            f.seek(max(0, (run / "log.jsonl").stat().st_size - 1000000))
            last = json.loads(f.read().splitlines()[-1])
        assert (last["version"], last["total_steps"]) == (status["version"], status["total_steps"])
        for name in ("dotnet", "game-v0.114.0"):
            (stage / name).symlink_to(Path(info["runtime_stage"]) / "release" / name, target_is_directory=True)
        if info.get("native_game_alias"):
            assert info["native_game_alias"]=="ritsu-06161/release/game-v0.114.0/game/v0.114.0"
            game = stage / info["native_game_alias"]
            game.parent.mkdir(parents=True,exist_ok=True)
            game.symlink_to(os.path.relpath(release/"game-v0.114.0/game/v0.114.0",game.parent),target_is_directory=True)
            assert game.samefile(release/"game-v0.114.0/game/v0.114.0")
        for name, value in {".forestcraft-campaign-id": info["campaign"], ".forestcraft-release": info["run_lineage"],
                            ".forestcraft-obs-revision": info["archive_sha256"]}.items():
            (stage / name).write_text(value + "\n")
        verified = dict(bundle=info["archive_sha256"], files=len(expected), verified_at=time.time())
        (work / "staged.json").write_text(json.dumps(verified, indent=2))
        result = dict(generation=info, runtime=verified, last_eval_version=load(stage / "recovery/generation.json")["last_eval_version"])
        (stage / receipt).write_text(json.dumps(result, indent=2) + "\n")
        os.rename(stage, destination)
        return result
    finally:
        if stage.exists():
            shutil.rmtree(stage)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for arg in ("index", "runtime", "state", "destination"):
        p.add_argument(arg, type=Path)
    a = p.parse_args()
    restored = restore(a.index, a.runtime, a.state, a.destination)
    print("Restored", restored["generation"]["version"], "with", restored["runtime"]["files"], "verified runtime files")

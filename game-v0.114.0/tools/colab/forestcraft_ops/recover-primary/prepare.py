"""Package a coherent model generation with the exact startup profile for the same campaign."""
import os
import fcntl
import hashlib
import json
import tarfile
from pathlib import Path

PROJECT_ROOT = Path(
    os.environ.get("FORESTCRAFT_PROJECT_ROOT") or Path(__file__).resolve().parents[4]
).expanduser().resolve()

d = Path(__file__).resolve().parent
c = d.parent
root = PROJECT_ROOT
mirror = root / "python/runs/forestcraft_colab"
generations = mirror.parent / ".forestcraft_recovery"


def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def load(p):
    return json.loads(p.read_text())


def prepare():
    history = {
        "scaling.json": "scaling/scaling.json",
        "priority/switch.json": "priority/switch.json",
        "engine_update/manifest.json": "obs-update/manifest.json",
        "engine_update/switch.json": "obs-update/switch.json",
        "memory_update/switch.json": "memory-update/switch.json",
        "memory_update/reason.json": "memory-update/reason.json",
        "replay_mix/manifest.json": "replay-mix/manifest.json",
        "replay_mix/switch.json": "replay-mix/learner-switch.json",
        "rewards_update/manifest.json": "reward-fix/manifest.json",
        "rewards_update/switch.json": "reward-fix/learner-switch.json",
    }
    sync_lock = mirror.parent / ("." + mirror.name + ".sync.lock")
    with (generations / ".freeze.lock").open("a") as lock, sync_lock.open("a") as synced:
        fcntl.flock(lock, fcntl.LOCK_SH)
        fcntl.flock(synced, fcntl.LOCK_SH)
        g = (generations / "current").resolve(strict=True)
        resume = load(g / "recovery.json")
        ritsu_release = load(c / "ritsu-06161/manifest.json")["bundle"]
        by_release = {}
        for switch_path in (mirror / "native_updates").glob("*/switch.json"):
            switch_data = load(switch_path)
            if switch_data["version"] <= resume["version"]:
                by_release[switch_data["release"]] = switch_path
        parent_runtime = resume["runtime_release"]
        native_chain = []
        observed = set()
        while parent_runtime in by_release:
            assert parent_runtime not in observed
            observed.add(parent_runtime)
            switch_path = by_release[parent_runtime]
            manifest = load(switch_path.parent / "manifest.json")
            assert manifest["bundle"] == parent_runtime
            native_chain.append((switch_path, manifest))
            parent_runtime = manifest["previous_primary"]
        compiler = next((n for n in (3,2) if (c/f"throughput5000/optimized-v{n}/manifest.json").is_file()
                         and parent_runtime==load(c/f"throughput5000/optimized-v{n}/manifest.json")["bundle"]),None)
        optimized = compiler is not None
        if optimized or parent_runtime == ritsu_release:
            stage, archive, current, profile_file = "ritsu-06161", "forestcraft-ritsu-06161.tar.gz", "ritsulib_0.6.16.1", "profile-ritsu-06161.json"
            prior = load(c / "reward-fix/manifest.json")
            previous_engine = prior["bundle"]
            history.update({current + "/manifest.json": stage + "/manifest.json",
                            current + "/switch.json": stage + "/learner-switch.json",
                            current + "/course-at-handoff.json": stage + "/course-at-handoff.json"})
            if optimized:
                prior = load(c / "ritsu-06161/manifest.json")
                previous_engine = prior["bundle"]
                archive="forestcraft-ppo.tar.gz"
                profile_file="profile-ppo-v3.json" if compiler==3 else "profile-ppo.json"
                for attempt in range(2,compiler+1):
                    stage=f"throughput5000/optimized-v{attempt}"
                    current="ppo_compile" if attempt==2 else "ppo_compile_tail"
                    history.update({current + "/manifest.json": stage + "/manifest.json",
                                    current + "/switch.json": f"throughput5000/candidate{attempt}/learner-switch.json",
                                    current + "/course-at-handoff.json": f"throughput5000/candidate{attempt}/course-at-handoff.json"})
                selection = mirror / "ppo_compile_selection/switch.json"
                if selection.is_file() and load(selection)["version"]<=resume["version"]:
                    assert load(selection)["release"]==parent_runtime
                    history.update({"ppo_compile_tail/manifest.json":"throughput5000/optimized-v3/manifest.json",
                                    "ppo_compile_tail/switch.json":"throughput5000/candidate3/learner-switch.json",
                                    "ppo_compile_tail/course-at-handoff.json":"throughput5000/candidate3/course-at-handoff.json",
                                    "ppo_compile_selection/enqueued.json":"throughput5000/fixed-ppo/enqueued.json",
                                    "ppo_compile_selection/switch.json":"throughput5000/fixed-ppo/learner-switch.json",
                                    "ppo_compile_selection/course-at-handoff.json":"throughput5000/fixed-ppo/course-at-handoff.json",
                                    "ppo_compile_selection/loaded-checkpoint.json":"throughput5000/fixed-ppo/loaded-checkpoint.json"})
        else:
            stage, archive, current, profile_file = "reward-fix", "forestcraft-reward.tar.gz", "rewards_update", "profile.json"
            prior = load(c / "replay-mix/manifest.json")
            previous_engine = prior["base"]
        for native_switch, native_manifest in reversed(native_chain):
            prior = load(c / stage / "manifest.json")
            assert prior["bundle"] == native_manifest["previous_primary"]
            previous_engine = prior["bundle"]
            stage = "throughput5000/"+native_switch.parent.name
            archive, = [p.name for p in (c/stage).glob("forestcraft-*.tar.gz")]
            current = "native_updates/"+native_switch.parent.name
            profile_file = "profile-"+native_switch.parent.name+".json"
            history.update({current+"/switch.json":stage+"/learner-switch.json"})
            history.update({current+"/"+n:stage+"/"+n for n in ("manifest.json","course-at-handoff.json","loaded-checkpoint.json","checkpoint-file.json","ppo-audit.py")})
        profile = load(d / profile_file)
        release = load(c / stage / "manifest.json")
        assert sha(c / stage / archive) == release["bundle"]
        config_source=d/"train-config.json"
        if sha(config_source)!=profile["config_sha256"]:
            config_source=d/"configurations"/(profile["config_sha256"]+".json")
        assert profile["config_sha256"] == sha(config_source)
        sampler_source=d/"learner-gpu-sampler.py"
        if sha(sampler_source)!=profile["sampler_sha256"]:
            sampler_source=d/"samplers"/(profile["sampler_sha256"]+".py")
        assert profile["sampler_sha256"] == sha(sampler_source)
        assert resume["runtime_release"] == release["bundle"]
        assert resume["engine_release"] == (ritsu_release if optimized and not native_chain else release["bundle"])
        switch = load(mirror / current / "switch.json")
        assert switch["version"] <= resume["version"] and switch["release"] == release["bundle"]
        assert switch["config_sha256"] == profile["config_sha256"] and release.get("previous_primary",release["base"]) == prior["bundle"]
        profile_source=d/profile_file
        assert load(g / "forestcraft/status.json")["version"] == resume["version"]
        assert not load(g / "forestcraft/archetypes_state.json")["mastered"]
        assert sha(g / "forestcraft/latest.pt") == resume["sha256"]
        files = {f"runs/forestcraft/{p.name}": p for p in (g / "forestcraft").iterdir() if p.is_file()}
        files.update({destination: mirror / source for source, destination in history.items()})
        files.update({"memory-update/train-config.json": config_source, "learner-gpu-sampler.py": sampler_source,
                      "recovery/profile.json": profile_source, "recovery/resume.py": d / "resume.py",
                      "recovery/generation.json": g / "recovery.json",
                      "recovery/runtime-files.json": c / stage / "file-hashes.json"})
        assert all(p.is_file() for p in files.values())
        state = d / "state.tar"
        tmp = state.with_suffix(".partial")
        with tarfile.open(tmp, "w") as tf:
            for name, path in files.items():
                tf.add(path, arcname=name, recursive=False)
        tmp.replace(state)
        meta = dict(archive_sha256=release["bundle"], state_sha256=sha(state), runtime_stage=stage, runtime_archive=archive, files=len(files),
                    checkpoint_sha256=resume["sha256"], version=resume["version"], total_steps=resume["total_steps"],
                    run_lineage=resume["release"], previous_engine_release=previous_engine, campaign=profile["tag"])
        if optimized and not native_chain:
            meta["native_game_alias"] = "ritsu-06161/release/game-v0.114.0/game/v0.114.0"
        out = d / "index.pending"
        out.write_text(json.dumps(meta, indent=2) + "\n")
        out.replace(d / "index.json")
        print("Prepared", meta["version"], meta["total_steps"], meta["files"], "files")


if __name__ == "__main__":
    prepare()

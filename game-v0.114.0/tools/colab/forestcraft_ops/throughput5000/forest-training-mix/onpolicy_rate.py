"""Compare two learning rates using fresh native training and the same unseen full games."""
import argparse
import importlib.util
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time
from types import SimpleNamespace

PROJECT_ROOT = Path(
    os.environ.get("FORESTCRAFT_PROJECT_ROOT") or Path(__file__).resolve().parents[5]
).expanduser().resolve()


here = Path(__file__).resolve().parent
study = here / "onpolicy-rate"
report = PROJECT_ROOT / "python/runs/forestcraft_colab/performance_5000/learning-diagnostics/onpolicy-rate"
sys.path.insert(0, str(here.parent / "glade-lesson"))
from build_roles import read, save, sha

initial = study / "initial.pt"
course = study / "course.json"
rates = {"original": 0.0003, "reduced": 0.00015}


def design():
    cap = read(here.parent / "step-continuation/natural-limit.json")
    state = read(course)
    release = read(here.parent / "glade-lesson/g4-release.json")
    assert sha(initial) == cap["sha"] and state == cap["course"]
    assert state["phase"] == "frontier" and state["full_card_pool"] and state["nostalgic_cards"]
    assert state["focus"] == ["combo", "fairy", "evolution", "unkilling"]
    spec = dict(start_version=cap["version"], start_steps=cap["steps"], initial_sha=cap["sha"],
                course_sha=sha(course), native=release["native"], package=release["bundle"],
                archetypes=state["focus"], training_seed=823147, ascension=10,
                effective_steps=262144, batch_steps=16384, epochs=3, minibatch=32, grad_accum=64,
                rates=rates, device="cpu", eval_weights=["raw", "ema"],
                seeds=[f"FOREST-ONPOLICY-RATE-HOLDOUT-{i:03d}" for i in range(80)])
    path = report / "design.json"
    if path.exists():
        assert read(path) == spec
    else:
        save(path, spec)
    return spec


def seeded_actor(rank, cfg, weights_path, output, stop):
    import numpy as np
    import torch
    from sts2rl.actor import run_actor
    cfg.seed=int(os.environ.get("FORESTCRAFT_STUDY_ACTOR_SEED",cfg.seed))
    torch.manual_seed(cfg.seed + rank)
    np.random.seed(cfg.seed + rank)
    run_actor(rank, cfg, weights_path, output, stop)


def train_arm(name, spec, *, macro_cross_segment=None, collection_timeout=None):
    import quality_probe as probe
    import numpy as np
    from sts2rl import train
    helper = importlib.util.spec_from_file_location("short_study", here.parent / "short-study.py")
    branch = importlib.util.module_from_spec(helper)
    helper.loader.exec_module(branch)
    ck = probe.torch.load(initial, mmap=True, map_location="cpu", weights_only=False)
    assert ck["version"] == spec["start_version"] and ck["total_steps"] == spec["start_steps"]
    assert [len(x) for x in (ck["state"], ck["opt"]["state"], ck["muon"]["buf"], ck["ema"])] == [163,124,38,162]
    cfg = dict(ck["config"])
    assert cfg["lr"] == rates["original"] and cfg["muon_lr"] is None
    assert cfg["minibatch"] * cfg["grad_accum"] == 2048 and cfg["epochs"] == spec["epochs"]
    cfg.update(lr=rates[name], seed=spec["training_seed"], actors=1, envs_per_actor=2, local_cpu_actors=0,
               actor_threads=1, actor_nice=0, actor_device="cpu", learner_device="cpu", learner_threads=4,
               learner_compile=False, collate_workers=1, queue_steps=0.15, bridge_port=0,
               minibatch=spec["minibatch"], grad_accum=spec["grad_accum"], save_every=1)
    if macro_cross_segment is not None:
        cfg["macro_cross_segment"] = macro_cross_segment
    directory = study / name / "train"
    directory.mkdir(parents=True, exist_ok=True)
    args = SimpleNamespace(batch_steps=spec["batch_steps"], budget=spec["effective_steps"],
                           epochs=spec["epochs"], checkpoint=initial, course=course)
    if collection_timeout is not None:
        args.collection_timeout=collection_timeout
    train.run_actor = seeded_actor
    recovery=study/"matched-restart.json"
    if recovery.is_file() and not (directory.parent/"short-training.json").is_file():
        plan=read(recovery);last=directory/"latest.pt"
        version=probe.torch.load(last,mmap=True,map_location="cpu",weights_only=False)["version"] if last.exists() else ck["version"]
        if version<plan["version"]:
            np.random.seed(spec["training_seed"])
            args.limit_version=plan["version"]
            branch.branch(args,ck,cfg,directory)
            del args.limit_version
        mid=probe.torch.load(last,mmap=True,map_location="cpu",weights_only=False)
        splits=directory.parent/"restart-verified.json"
        if not splits.is_file():
            assert mid["version"]==plan["version"] and mid["obs_format"]==30
            assert [len(mid["state"]),len(mid["opt"]["state"]),len(mid["muon"]["buf"]),len(mid["ema"])]==[163,124,38,162]
            if name=="original":assert sha(last)==plan["checkpoint_sha"]
            save(splits,dict(version=mid["version"],steps=mid["total_steps"],sha=sha(last),new_actor_seed=plan["new_seed"]))
        del mid
        os.environ.update(FORESTCRAFT_STUDY_ACTOR_SEED=str(plan["new_seed"]),STS2_ACTOR_ENGINE_RECYCLE_MIB="560")
        np.random.seed(plan["new_seed"]);args.collection_timeout=300
    else:np.random.seed(spec["training_seed"])
    branch.branch(args, ck, cfg, directory)
    final = probe.torch.load(directory / "latest.pt", mmap=True, map_location="cpu", weights_only=False)
    receipt = read(directory.parent / "short-training.json")
    assert final["config"]["lr"] == final["muon"]["lr"] == rates[name]
    assert all(g["lr"] == rates[name] for g in final["opt"]["param_groups"])
    assert len(final["opt"]["state"]) == 124 and len(final["ema"]) == 162 and len(final["muon"]["buf"]) == 38
    assert all(1 <= e <= spec["epochs"] for e in receipt["epochs"])
    save(report / f"{name}-training.json", dict(**receipt, lr=rates[name], native=spec["native"],
         initial_course_sha=spec["course_sha"], training_config_sha=sha(directory.parent / "training.json")))


def examine(name, weights, spec):
    import quality_probe as probe
    ck_path = initial if name == "initial" else study / name / "train/latest.pt"
    expected = spec["initial_sha"] if name == "initial" else read(report / f"{name}-training.json")["final_sha256"]
    assert sha(ck_path) == expected
    ck = probe.torch.load(ck_path, mmap=True, map_location="cpu", weights_only=False)
    cfg_path = study / name / "eval-config.json"
    save(cfg_path, ck["config"])
    cfg = probe.TrainConfig.from_args(["--config", str(cfg_path)])
    assert cfg.nostalgic_cards and cfg.full_card_pool and cfg.eval_merge_equiv
    probe.torch.set_num_threads(2)
    probe.torch.set_num_interop_threads(1)
    net = probe.PolicyValueNet(cfg.model).eval()
    state = ck["state"] if weights == "raw" else {k: ck["ema"].get(k, v).to(v.dtype) for k, v in ck["state"].items()}
    probe.load_state(net, state)
    version = ck["version"]
    del ck, state
    tag = f"{name}-{weights}"
    exam = dict(version=version, seeds=spec["seeds"], archetypes=spec["archetypes"],
                checkpoint_sha=expected, weights=weights, native=spec["native"], ascension=10)
    design_path = report / f"{tag}-design.json"
    if design_path.exists():
        assert read(design_path) == exam
    else:
        save(design_path, exam)
    raw = report / f"{tag}-runs.jsonl"
    rows = probe.full_runs(net, cfg, exam, raw)
    assert {r["seed"] for r in rows} == set(spec["seeds"])
    summary = dict(wins=sum(r["win"] for r in rows), runs=len(rows), mean_floor=statistics.mean(r["floor"] for r in rows),
                   finished=sum(r["finished"] for r in rows), stuck=sum(r["stuck"] for r in rows),
                   act3=sum(r["act"] >= 2 for r in rows), run_sha=sha(raw))
    save(report / f"{tag}.json", {**exam, **summary})


def compare(spec):
    def games(arm, mode):
        path = report / f"{arm}-{mode}-runs.jsonl"
        assert read(report / f"{arm}-{mode}.json")["run_sha"] == sha(path)
        return {r["seed"]: r for r in map(json.loads, path.read_text().splitlines())}
    pairs = []
    for mode in spec["eval_weights"]:
        for start, end in (("initial", "original"), ("initial", "reduced"), ("original", "reduced")):
            left, right = games(start, mode), games(end, mode)
            assert set(left) == set(right) == set(spec["seeds"])
            pairs.append(dict(start=start, end=end, mode=mode, runs=len(left),
                              wins_start=sum(v["win"] for v in left.values()), wins_end=sum(v["win"] for v in right.values()),
                              gained=sum(right[s]["win"] and not left[s]["win"] for s in left),
                              lost=sum(left[s]["win"] and not right[s]["win"] for s in left),
                              paired_mean_floor_change=statistics.mean(right[s]["floor"]-left[s]["floor"] for s in left)))
    save(report / "comparison.json", dict(design_sha=sha(report / "design.json"), comparisons=pairs, completed_at=time.time()))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["schedule", "train", "exam", "summary"])
    parser.add_argument("arm", nargs="?", choices=["original", "reduced", "initial"])
    parser.add_argument("mode", nargs="?", choices=["raw", "ema"])
    args = parser.parse_args()
    if args.action in ("train", "exam"):
        import fcntl
        local_memory_slot = (here / "local-study-memory.lock").open("a")
        fcntl.flock(local_memory_slot, fcntl.LOCK_EX if args.action == "train" else fcntl.LOCK_SH)
    spec = design()
    if args.action == "schedule":
        jobs = [["train", name] for name in rates]
        jobs.extend(["exam", arm, mode] for arm in ("initial", *rates) for mode in spec["eval_weights"])
        for command in jobs:
            with (study / ("-".join(command) + ".log")).open("a") as log:
                subprocess.run([sys.executable, "-u", __file__, *command], check=True, stdout=log, stderr=subprocess.STDOUT)
        compare(spec)
    elif args.action == "train":
        assert args.arm in rates
        train_arm(args.arm, spec)
    elif args.action == "exam":
        assert args.arm and args.mode
        examine(args.arm, args.mode, spec)
    else:
        compare(spec)


if __name__ == "__main__":
    main()

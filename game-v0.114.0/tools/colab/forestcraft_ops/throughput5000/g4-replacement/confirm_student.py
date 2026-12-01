"""Compare the fixed student and a contemporary PPO checkpoint on the independent teacher replication seeds."""
import fcntl
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

from prepare import here, t, read, save, sha, run

comparison = run / "performance_5000/learning-diagnostics/probability-confirmation"
out = comparison.parent / "single-student-confirmation"
lab = here / "single-student/confirmation"
lab.mkdir(parents=True, exist_ok=True)
out.mkdir(parents=True, exist_ok=True)


def pin(name, src, meta):
    dest = lab / (name + ".pt")
    if not dest.is_file():
        try:
            os.link(src, dest)
        except OSError:
            tmp = dest.with_suffix(".incoming")
            shutil.copyfile(src, tmp)
            os.replace(tmp, dest)
    assert sha(dest) == meta["sha"]
    save(lab / (name + ".json"), meta)


def design():
    path = out / "design.json"
    if path.is_file():
        return read(path)
    first = read(here / "local-student-exam-result.json")
    assert first["games"] == 240 and first["wins"]["student"] > first["wins"]["parent"]
    d = read(comparison / "design.json")
    assert len(d["seeds"]) == len(set(d["seeds"])) == 256 and not d["boss_seeds"]
    assert not set(d["seeds"]) & set(read(here / "student-exam-plan.json")["seeds"])
    fit = read(here / "local-student-fit.json")
    student = dict(version=25130, sha=fit["weights"], distillation_design=fit["plan"], weights="distilled")
    pin("student", here / "single-student/local/single-student/student.pt", student)
    kit = (run.parent / ".forestcraft_recovery/current").resolve()
    recover = read(kit / "recovery.json")
    if (lab / "current.json").exists():
        current = read(lab / "current.json")
        assert sha(lab / "current.pt") == current["sha"]
    else:
        current = dict(version=recover["version"], steps=recover["total_steps"], sha=recover["sha256"],
                       release=recover["runtime_release"], weights="ema")
        pin("current", kit / "forestcraft/latest.pt", current)
    release = read(t/"closed-hand/g4-release.json")
    assert current["release"] == release["bundle"] and release["native"] == d["native"]
    plan = dict(d, first_single_student_exam=sha(here/"local-student-exam-result.json"),
                parent_study=sha(comparison/"design.json"), student=student, current=current,
                comparison="Both single policies play every independent replication seed at A10 with the same CPU evaluator and native simulator as the teacher and parent.")
    save(path, plan)
    return plan


def evaluate(arm):
    sys.path.insert(0, str(t/"macro-cuts"))
    import quality
    d = design()
    assert arm in ("student", "current") and read(lab/(arm+".json")) == d[arm]
    quality.examine(arm, d, lab=lab, report=out, spec=read(t/"closed-hand/g4-release.json"),
                    loop_log=str(lab/(arm+"-loops.jsonl")))


def main():
    d = design()
    if sys.argv[1:] == ["pin"]:
        print(json.dumps(dict(student=d["student"]["sha"], current=d["current"], seeds=len(d["seeds"]))))
        return
    if sys.argv[1:]:
        evaluate(sys.argv[1])
        return
    with (t/"boss-confirmation/native-study-slot.lock").open("a") as native, (t/"forest-training-mix/local-study-memory.lock").open("a") as mem:
        fcntl.flock(native, fcntl.LOCK_EX)
        fcntl.flock(mem, fcntl.LOCK_EX)
        for arm in ("student", "current"):
            if not (out/(arm+".json")).is_file():
                subprocess.run([sys.executable, "-u", __file__, arm], check=True)
    import numpy as np
    tables = {}
    for arm in ("student", "current", "teacher", "control"):
        loc, tag = (out, arm) if arm in ("student", "current") else (comparison/arm, "after")
        info = read(loc/(tag+".json"))
        source = loc/(tag+"-runs.jsonl")
        assert sha(source) == info["per_seed"] and info["run"]["n"] == len(d["seeds"])
        tables[arm] = {r["seed"]: r["win"] for line in source.open() if (r:=json.loads(line))["kind"]=="run"}
        assert set(tables[arm]) == set(d["seeds"])
    pairs = {}
    for arm in ("current", "teacher", "control"):
        delta = np.array([int(tables["student"][s])-int(tables[arm][s]) for s in d["seeds"]])
        interval = np.random.default_rng(2513001).choice(delta, (8000, len(delta))).mean(1)
        pairs[arm] = dict(gained=int(sum(delta>0)), lost=int(sum(delta<0)), difference=float(delta.mean()),
                          paired_bootstrap_95=np.quantile(interval,[.025,.975]).tolist())
    save(out/"result.json", dict(design=sha(out/"design.json"), games=len(d["seeds"]), pairs=pairs,
                               wins={k:sum(v.values()) for k,v in tables.items()}))


if __name__ == "__main__":
    main()

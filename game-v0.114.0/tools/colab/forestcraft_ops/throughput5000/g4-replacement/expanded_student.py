"""Fit one Forestcraft policy using the full preassigned corpus and compare it with the initial student."""
import fcntl
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import time

from prepare import here, t, run, read, save, sha

base = here / "single-student/local"
work = here / "single-student/expanded"
out = run / "performance_5000/learning-diagnostics/single-student-expanded"
runtime = t / "closed-hand/g4-release.json"


def same_plan(path, value):
    if path.exists():
        if read(path) != value:
            raise ValueError(f"Different experiment at {path}")
    else:
        save(path, value)


def setup():
    work.mkdir(parents=True, exist_ok=True)
    out.mkdir(parents=True, exist_ok=True)
    previous = read(base / "student-plan.json")
    confirmation = out.parent / "probability-confirmation/result.json"
    teacher = read(confirmation)
    assert teacher["n"] == 256 and teacher["paired_bootstrap_95"][0] > 0
    source = read(here / "positions-plan.json")
    seeds = {r["seed"]: r for r in source["seeds"]}
    assert source["weights"] == read(here / "standby-eval-design.json")["weights"]
    games = []
    receipts = []
    for role in ("aws","gce"):
        directory = here / "positions" / role
        for row in read(directory / "receipts.json"):
            target = seeds[row["seed"]]
            assert all(row[k] == v for k, v in target.items())
            receipts.append(row["seed"])
            if not row["n"]:
                continue
            file = directory / (row["seed"] + ".pkl.gz")
            assert sha(file) == row["sha"] and file.stat().st_size == row["bytes"]
            games.append((file, dict(file=file.name, sha=row["sha"], split=target["split"], n=row["n"])))
    assert len(receipts) == len(set(receipts)) == len(seeds) == 384 and set(receipts) == set(seeds)
    original = {g["file"]: g for g in previous["games"]}
    included = dict((g["file"],g) for _,g in games)
    assert all(included[k] == v for k,v in original.items()) and previous["prescribed"] == 128
    games.sort(key=lambda x:x[0].name)
    bundle = work / "student-corpus.tar"
    if not bundle.is_file():
        tmp = bundle.with_suffix(".next")
        with tarfile.open(tmp,"w") as arc:
            for file, _ in games:
                info = arc.gettarinfo(str(file),arcname=file.name)
                info.mtime = info.uid = info.gid = 0
                info.uname = info.gname = ""
                with file.open("rb") as stream:
                    arc.addfile(info,stream)
        os.replace(tmp,bundle)
    plan = dict(previous, games=[g for _,g in games], prescribed=len(seeds), bundle=sha(bundle),
                steps=3*previous["steps"], threads=2, origin=sha(here/"positions-plan.json"), prior=sha(base/"student-plan.json"),
                execution="All preassigned training games with the original chronological teacher ensemble, three times the optimizer updates, and the original whole-game split.")
    same_plan(work/"student-plan.json",plan)
    fit_program = here / "student_fit_guest.py"
    if not (work / fit_program.name).is_file():
        shutil.copyfile(fit_program,work/fit_program.name)
    assert sha(work/fit_program.name) == sha(base/fit_program.name) == sha(fit_program)
    output = work / "single-student"
    output.mkdir(exist_ok=True)
    for member in plan["teachers"]:
        name = "ema-" + str(member["version"]) + ".pt"
        if not (output/name).is_file():
            os.link(base / "single-student" / name, output/name)
        assert sha(output/name) == member["weights"]
    exam = [f"FOREST-DATA-SCALE-HELDOUT-{i:03d}" for i in range(240)]
    for previous_study in (here/"student-exam-plan.json",out.parent/"probability-confirmation/design.json",out.parent/"probability-ensemble/design.json"):
        assert not set(exam) & set(read(previous_study)["seeds"])
    assert not set(exam) & set(seeds)
    d = dict(seeds=exam,boss_seeds={},native=plan["native"],archetypes=source["archetypes"],design=sha(work/"student-plan.json"),
             small=read(here/"local-student-fit.json")["weights"],teacher_replication=sha(confirmation),fit_source=sha(fit_program),
             examples={k:sum(g["n"] for _,g in games if g["split"]==k) for k in ("train","held")},
             games={k:sum(seeds[k0]["split"]==k for k0 in seeds) for k in ("train","held")},
             evaluation="Both individual students play every new A10 seed on CPU using identical merged-greedy decisions and simulator. Include every terminal loss and interruption.")
    same_plan(out/"design.json",d)
    return d


def fit():
    d=setup()
    result=work/"single-student/result.json"
    if not result.is_file():
        subprocess.run([sys.executable,"-I","-u",str(work/"student_fit_guest.py")],check=True,
                       env=dict(os.environ,OMP_NUM_THREADS="2",MKL_NUM_THREADS="2",OPENBLAS_NUM_THREADS="1"))
    r=read(result)
    assert sha(work/"single-student/student.pt")==r["weights"] and r["plan"]==d["design"] and r["data"]==d["examples"]
    save(out/"fit.json",r)


def examine(arm):
    sys.path.insert(0,str(t/"macro-cuts"))
    import quality
    d=read(out/"design.json")
    source=base if arm=="small" else work
    r=read(source/"single-student/result.json")
    dest=work/(arm+".pt")
    if not dest.exists():
        os.link(source/"single-student/student.pt",dest)
    same_plan(work/(arm+".json"),dict(sha=r["weights"],version=25130,weights="distilled",distillation_design=r["plan"]))
    quality.examine(arm,d,lab=work,report=out,spec=read(runtime),loop_log=str(work/(arm+"-loops.jsonl")))


def compare():
    import json
    import numpy as np
    d=read(out/"design.json")
    groups={}
    for arm in ("small","expanded"):
        data=out/(arm+"-runs.jsonl")
        meta=read(out/(arm+".json"))
        assert sha(data)==meta["per_seed"] and meta["run"]["n"]==len(d["seeds"])
        groups[arm]={r["seed"]:int(r["win"]) for line in data.open() if (r:=json.loads(line))["kind"]=="run"}
        assert set(groups[arm])==set(d["seeds"])
    delta=np.array([groups["expanded"][k]-groups["small"][k] for k in d["seeds"]])
    draws=np.random.default_rng(63842).choice(delta,(8000,len(delta))).mean(1)
    save(out/"result.json",dict(design=sha(out/"design.json"),n=len(delta),wins={k:sum(v.values()) for k,v in groups.items()},
         gained=int(sum(delta>0)),lost=int(sum(delta<0)),difference=float(delta.mean()),
         paired_bootstrap_95=np.quantile(draws,[.025,.975]).tolist(),at=time.time()))


def main():
    if sys.argv[1:] in (["small"],["expanded"]):
        examine(sys.argv[1])
        return
    if sys.argv[1:]==["prepare"]:
        d=setup();print(d["games"],d["examples"],flush=True);return
    if sys.argv[1:]:
        raise SystemExit("Unexpected study argument")
    work.mkdir(parents=True,exist_ok=True)
    with (work/"study.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        fit()
        # Training reads only the already captured arrays. Whole-game evaluations
        # share the existing native-engine slot with the separate replication.
        with (t/"boss-confirmation/native-study-slot.lock").open("a") as native:
            fcntl.flock(native,fcntl.LOCK_EX)
            for arm in ("small","expanded"):
                if not (out/(arm+".json")).is_file():
                    subprocess.run([sys.executable,"-u",__file__,arm],check=True)
        compare()

if __name__=="__main__":
    main()

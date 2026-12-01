"""Compare the same single policy before and after the bounded training interval on unseen seeds."""
import gzip
import errno
import fcntl
import json
import os
import shutil
from pathlib import Path
import subprocess
import sys
import time

from prepare import here, out, t, root, run, read, save, sha, tree

checkpoints = here / "checkpoints"
full = out / "fresh-runs"
pairs = out / "reserved-pairs"
primary = read(t / "arrow-release/g4-release.json")
for folder in (checkpoints, full, pairs):
    folder.mkdir(exist_ok=True)


def designs():
    learn = read(here / "design.json")
    split_path = out.parent / "learning-diagnostics/solver-practice-chains/split.json"
    split = read(split_path)
    assert sha(split_path) == learn["split"] and set(split["reserved"]).isdisjoint(learn["eligible"])
    data = run / "solver/act3-chain-training-tickets.json.gz"
    assert sha(data) == split["source"]
    bank = {r["id"]:r["spec"] for r in json.loads(gzip.decompress(data.read_bytes())) if r["id"] in split["reserved"]}
    focus = read(tree("g4", primary) / primary["config_member"])["active_archetypes"]
    assert len(bank) == 18 and all(set(v["archetypes"]) == set(focus) for v in bank.values())
    common = dict(native=primary["native"], archetypes=focus, ascension=10, weights="ema",
                  comparison="Paired checkpoints from one continuing learner. Learning from ordinary games also contributes.")
    games = dict(**common, seeds=[f"FOREST-PAIR-TRANSFER-RUN-{i:03d}" for i in range(80)], boss_seeds={})
    bosses = dict(**common, eligible=sorted(bank), split=sha(split_path),
                  seeds={k:[f"FOREST-PAIR-TRANSFER-{k}-{i}" for i in range(3)] for k in sorted(bank)})
    for directory, value in ((full, games), (pairs, bosses)):
        path = directory / "design.json"
        if path.exists():
            assert read(path) == value
        else:
            save(path, value)
    return games, bosses, bank


def pin(arm, minimum):
    proof = checkpoints / (arm + ".json")
    dst = checkpoints / (arm + ".pt")
    if proof.exists():
        r = read(proof)
        assert r["version"] >= minimum and r["sha"] == sha(dst)
        return r
    generation = (run.parent / ".forestcraft_recovery/current").resolve()
    owner = read(generation / "recovery.json")
    if owner["version"] < minimum or owner["runtime_release"] != primary["bundle"]:
        return None
    temp = dst.with_suffix(".next")
    temp.unlink(missing_ok=True)
    try:
        source=generation / "forestcraft/latest.pt"
        try:
            os.link(source,temp)
        except OSError as exc:
            if exc.errno!=errno.EXDEV:raise
            with source.open("rb") as src,temp.open("xb") as copy:
                shutil.copyfileobj(src,copy,4<<20)
    except FileNotFoundError:
        temp.unlink(missing_ok=True)
        return None
    assert sha(temp) == owner["sha256"]
    temp.replace(dst)
    r = dict(version=owner["version"], steps=owner["total_steps"], sha=owner["sha256"], runtime=owner["runtime_release"])
    save(proof, r)
    save(out / (arm + "-checkpoint.json"), r)
    return r


def exam(arm, mode):
    games, bosses, bank = designs()
    spec = read(checkpoints / (arm + ".json"))
    assert spec["runtime"] == primary["bundle"]
    if mode == "full":
        sys.path.insert(0, str(t/"macro-cuts"))
        import quality
        quality.examine(arm, games, lab=checkpoints, report=full, spec=primary)
    else:
        sys.path.insert(0, str(t/"boss-confirmation"))
        import heldout_pairs
        image = tree("g4", primary)
        native = image / "game-v0.114.0/engine/Sts2Headless/bin/Release/net9.0/Sts2Headless.dll"
        assert sha(native) == bosses["native"]
        heldout_pairs.assess(arm, dict(bosses, versions={arm:spec}), bank, out=pairs, quality=checkpoints,
                             img=image, release=primary, dll=native)


def summarize():
    import numpy as np
    result = {}
    for name, folder, suffix in (("full_runs", full, "-runs.jsonl"), ("double_boss", pairs, "-fights.jsonl")):
        rows = [{r["seed"]:r for l in (folder/(arm+suffix)).open() if (r:=json.loads(l))} for arm in ("before", "after")]
        a,b = rows
        assert a.keys() == b.keys() and len(a) == (80 if folder == full else 54)
        groups = {}
        for seed in sorted(a):
            groups.setdefault(a[seed].get("id", seed), []).append(int(b[seed]["win"])-int(a[seed]["win"]))
        effects = [np.mean(v) for v in groups.values()]
        boot = np.random.default_rng(621488).choice(effects, (5000,len(effects))).mean(1)
        result[name] = dict(worlds=len(a), independent_roots=len(effects), before_wins=sum(v["win"] for v in a.values()),
                            after_wins=sum(v["win"] for v in b.values()), gained=sum(b[k]["win"] and not a[k]["win"] for k in a),
                            lost=sum(a[k]["win"] and not b[k]["win"] for k in a), difference=float(np.mean(effects)),
                            paired_root_bootstrap_95=np.quantile(boot,[.025,.975]).tolist(),
                            stuck=[sum(v["stuck"] for v in arm.values()) for arm in rows])
    pins={v:read(checkpoints/(v+".json")) for v in ("before","after")}
    first=read(here/"tpu-admission.json")["first_ppo"]["version"]
    last=read(here/"endpoint.json")["version"]
    save(out/"transfer-result.json",dict(results=result,checkpoints=pins,first_trial_commit=first,last_observed_trial_commit=last,
         updates_from_before_checkpoint_to_first_commit=first-pins["before"]["version"],
         updates_from_endpoint_to_after_checkpoint=pins["after"]["version"]-last,at=time.time()))


def main():
    designs()
    if len(sys.argv) == 3:
        exam(*sys.argv[1:])
        return
    for arm in ("before", "after"):
        while not (checkpoints/(arm+".json")).exists():
            if read(run/"archetypes_state.json")["mastered"] or (here/"cancelled.json").exists():
                return
            time.sleep(18)
        for mode,folder in (("pairs",pairs),("full",full)):
            if not (folder/(arm+".json")).exists():
                while int(next(l for l in Path("/proc/meminfo").read_text().splitlines() if l.startswith("MemAvailable:")).split()[1]) < 1750*1024:
                    if read(run/"archetypes_state.json")["mastered"]:return
                    time.sleep(20)
                with (t/"boss-confirmation/native-study-slot.lock").open("a") as slot:
                    fcntl.flock(slot,fcntl.LOCK_EX)
                    subprocess.run([sys.executable, "-u", __file__, arm, mode], check=True)
    summarize()


if __name__ == "__main__":
    main()

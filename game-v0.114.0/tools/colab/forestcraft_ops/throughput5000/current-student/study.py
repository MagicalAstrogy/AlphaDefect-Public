"""Distill recent evaluated Forestcraft policies and compare one student on disjoint full games."""
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import threading
import time

PROJECT_ROOT = Path(
    os.environ.get("FORESTCRAFT_PROJECT_ROOT") or Path(__file__).resolve().parents[5]
).expanduser().resolve()

here = Path(__file__).resolve().parent
t = here.parent
run = PROJECT_ROOT / "python/runs/forestcraft_colab"
out = run / "performance_5000/learning-diagnostics" / here.name
move = t / "tpu-zone-replacement"
transfer = move / "primary-transfer"
previous = t / "g4-replacement"
original = previous / "single-student/local"
fit_dir = here / "single-student"
variants = ("student", "parent", "latest")


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_once(path, doc):
    if path.is_file():
        assert read(path) == doc, path
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        pending = path.with_suffix(".writing")
        pending.write_text(json.dumps(doc, indent=2) + "\n")
        pending.replace(path)


def runtime():
    role = read(move / "g4-release.json")
    image = Path(role["directory"]) / "extracted"
    game = image / "game-v0.114.0"
    dll = game / "engine/Sts2Headless/bin/Release/net9.0/Sts2Headless.dll"
    assert sha(dll) == role["native"] == read(move / "g4-started.json")["native"]
    os.environ.update(STS2_DLL=str(dll), STS2_GAME_DIR=str(game / "game/v0.114.0"),
                      STS2_DOTNET=str(image / "dotnet/dotnet"), STS2_VOCAB=str(game / "engine/catalog/vocab.txt"),
                      STS2_NO_DOWNSIDE_RELICS=str(game / "engine/catalog/no_downside_relics.txt"),
                      DOTNET_EnableWriteXorExecute="0", DOTNET_TieredPGO="1",
                      STS2_ACTOR_ENGINE_RECYCLE_MIB="480")
    sys.path.insert(0, str(game / "python"))
    return role, image


def prepare():
    import torch
    role, image = runtime()
    history = read(transfer / "best-history.json")
    source = read(move / "source-fenced.json")
    table = history["files"]
    fit_dir.mkdir(exist_ok=True)
    chosen = history["versions"][:3][::-1]
    raw_files = {v: here / f"v{v}.pt" for v in chosen}
    if not all(p.exists() for p in raw_files.values()):
        archive = transfer / "best-history.tar.gz"
        assert sha(archive) == history["archive"]
        with tarfile.open(archive) as tar:
            index = tar.extractfile("index.json").read()
            assert hashlib.sha256(index).hexdigest() == table["index.json"]
            entries = json.loads(index)["best"]
            assert [e["version"] for e in entries[:3]][::-1] == chosen
            assert all(e["seed_set"] == "EVAL@arch0" for e in entries)
            for v, p in raw_files.items():
                if p.exists():
                    continue
                temp = p.with_suffix(".incoming")
                with temp.open("wb") as dest, tar.extractfile(p.name) as src:
                    shutil.copyfileobj(src, dest, 4 << 20)
                assert sha(temp) == table[p.name]
                temp.replace(p)
    old = read(original / "student-plan.json")
    corpus = here / "student-corpus.tar"
    if not corpus.exists():
        os.link((original / corpus.name).resolve(), corpus)
    assert sha(corpus) == old["bundle"]
    teachers = []
    for v, p in raw_files.items():
        assert sha(p) == table[p.name]
        dest = fit_dir / f"ema-{v}.pt"
        if not dest.exists():
            tensors = torch.load(p, mmap=True, weights_only=False, map_location="cpu")
            assert len(tensors) == 163 and all(torch.is_tensor(x) for x in tensors.values())
            temp = dest.with_suffix(".incoming")
            torch.save(dict(state=tensors, version=v, checkpoint=table[p.name]), temp)
            temp.replace(dest)
            del tensors
        teachers.append(dict(version=v, checkpoint=table[p.name], weights=sha(dest)))
    frozen = here / "latest-full.pt"
    if not frozen.is_file():
        gen = transfer / "source-generation"
        assert read(gen / "index.json")["checkpoint_sha256"] == source["sha"]
        temp = frozen.with_suffix(".incoming")
        with tarfile.open(gen / "state.tar") as tar, tar.extractfile("runs/forestcraft/latest.pt") as src, temp.open("wb") as dest:
            shutil.copyfileobj(src, dest, 4 << 20)
        assert sha(temp) == source["sha"]
        temp.replace(frozen)
    assert sha(frozen) == source["sha"]
    ck = torch.load(frozen, weights_only=False, mmap=True, map_location="cpu")
    assert ck["version"] == source["version"] and ck["total_steps"] == source["total_steps"]
    assert ck["config"]["model"] == old["model"] and ck["config"]["eval_use_ema"]
    assert set(ck["ema"]) <= set(ck["state"]) and len(ck["ema"]) == 162
    plan = {k:old[k] for k in ("games","prescribed","origin","bundle","steps","batch","lr","seed","held_n","label_batch","model")}
    plan.update(teachers=teachers, version=source["version"], checkpoint=source["sha"], boot=Path("/proc/sys/kernel/random/boot_id").read_text().strip(),
                runtime_stage=str(image), native=role["native"], threads=2,
                original_corpus_native=old["native"], prior_fit=sha(original / "student-plan.json"))
    write_once(here / "student-plan.json", plan)
    fit = previous / "student_fit_guest.py"
    copy = here / fit.name
    if not copy.exists():
        shutil.copyfile(fit, copy)
    assert sha(copy) == sha(fit) == sha(original / fit.name)
    seeds = [f"FOREST-RECENT-STUDENT-{source['version']}-{i:03d}" for i in range(192)]
    assert all(s not in {Path(row["file"]).name.split(".")[0] for row in plan["games"]} for s in seeds)
    write_once(out / "design.json", dict(version=source["version"], steps=source["total_steps"], checkpoint=source["sha"],
               native=role["native"], role=role["bundle"], fit=sha(here / "student-plan.json"), fit_code=sha(copy),
               source_index=table["index.json"], teachers=teachers, initial_student=teachers[-1]["version"], seeds=seeds,
               historical_corpus_native=old["native"], training_rows=sum(x["n"] for x in plan["games"] if x["split"]=="train"),
               held_rows=sum(x["n"] for x in plan["games"] if x["split"]=="held"), archetypes=source["course"]["focus"],
               full_card_pool=True, nostalgic_cards=True, ascension=10, variants=list(variants),
               rule="Take the first three entries of the immutable pre-transfer best index. Start one student at the highest-ranked member. Use the original 128 training-source games and their original split. Hold all 192 native full-game evaluation seeds out of model fitting and teacher selection.",
               outcome="Paired wins, interruptions and floor over every seed for the single student, its strongest indexed parent and the transfer checkpoint EMA."))


def fit():
    with (t / "forest-training-mix/local-study-memory.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        prepare()
        if not (fit_dir / "result.json").is_file():
            subprocess.run([sys.executable,"-I","-u",str(here / "student_fit_guest.py")], check=True)
        receipt = read(fit_dir / "result.json")
        assert sha(fit_dir / "student.pt") == receipt["weights"] and receipt["plan"] == read(out / "design.json")["fit"]
        write_once(out / "fit.json", receipt)


def examine(name):
    role, image = runtime()
    from sts2rl.config import TrainConfig
    from sts2rl.model import PolicyValueNet, load_state
    from sts2rl.evaluator import MODE_RUN, play
    import torch
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    design = read(out / "design.json")
    cfg = TrainConfig.from_args(["--config", str(image / role["config_member"])])
    assert cfg.nostalgic_cards and cfg.full_card_pool and cfg.eval_merge_equiv and design["ascension"] == 10
    files = {"student":fit_dir / "student.pt", "parent":here / f"v{design['initial_student']}.pt", "latest":here / "latest-full.pt"}
    expected = {"student":read(out / "fit.json")["weights"], "parent":design["teachers"][-1]["checkpoint"], "latest":design["checkpoint"]}
    assert sha(files[name]) == expected[name]
    blob = torch.load(files[name], map_location="cpu", mmap=True, weights_only=False)
    if name == "student":
        assert blob["distillation"]["design"] == design["fit"] and blob["obs_format"] == 30
        state = blob["state"]
    elif name == "latest":
        state = {k:blob["ema"].get(k,v).to(v.dtype) for k,v in blob["state"].items()}
    else:
        state = blob
    net = PolicyValueNet(cfg.model).eval()
    load_state(net, state)
    del state, blob
    rows_path = out / (name+"-runs.jsonl")
    if rows_path.exists():
        with rows_path.open("rb+") as stream:
            raw = stream.read()
            end = raw.rfind(b"\n") + 1
            stream.truncate(end)
        rows = [json.loads(line) for line in raw[:end].splitlines()]
    else:
        rows = []
    seen = {r["seed"] for r in rows}
    assert len(rows) == len(seen) and seen <= set(design["seeds"])
    assert all(r["weights"] == expected[name] for r in rows)
    requested = iter(s for s in design["seeds"] if s not in seen)
    def next_task():
        seed = next(requested, None)
        if seed is None:
            return None
        req = dict(op="reset",mode="run",character=cfg.character,ascension=10,seed=seed,tag=seed,
                   archetypes=design["archetypes"],privileged=False,obs_format=30,snapshots=True,
                   route_summary=cfg.route_summary,**cfg.cut_flags(evaluating=True))
        return req,MODE_RUN,"run"

    def record_game(result):
        key = result["seed"]
        assert key == result["tag"] and key not in seen and result["archetypes"] == design["archetypes"]
        row = {k:result[k] for k in ("seed","win","finished","stuck","act","floor")}
        row["weights"] = expected[name]
        with rows_path.open("a") as stream:
            stream.write(json.dumps(row,separators=(",",":")) + "\n")
        seen.add(key)
        rows.append(row)

    with torch.inference_mode():
        play(net,"cpu",next_task,1,threading.Event(),on_result=record_game,policy={"merge":True},
             caps=dict(run=cfg.max_steps_run,combat=cfg.max_steps_combat,fight=cfg.max_steps_fight),
             time_cap=cfg.eval_time_cap,loop_log=str(here / (name+"-engine-events.log")))
    assert seen == set(design["seeds"])
    write_once(out / (name+".json"),dict(weights=expected[name],design=sha(out / "design.json"),games=len(rows),
               wins=sum(r["win"] for r in rows),stuck=sum(r["stuck"] for r in rows),per_seed=sha(rows_path)))


def compare():
    import numpy as np
    design = read(out / "design.json")
    tables = {}
    for a in variants:
        p = out / (a+"-runs.jsonl")
        assert sha(p) == read(out / (a+".json"))["per_seed"]
        tables[a] = {r["seed"]:r for r in map(json.loads,p.read_text().splitlines())}
        assert set(tables[a]) == set(design["seeds"])
    pairs = {}
    for a in variants[1:]:
        delta = np.array([int(tables["student"][s]["win"])-int(tables[a][s]["win"]) for s in design["seeds"]])
        draws = np.random.default_rng(940915).choice(delta,(8000,len(delta))).mean(axis=1)
        pairs[a] = dict(gains=int(sum(delta>0)),losses=int(sum(delta<0)),difference=float(delta.mean()),
                        paired_bootstrap_95=np.quantile(draws,[.025,.975]).tolist())
    write_once(out / "result.json",dict(design=sha(out / "design.json"),n=len(design["seeds"]),paired=pairs,
               wins={a:sum(r["win"] for r in rows.values()) for a,rows in tables.items()}))


if __name__ == "__main__":
    action = sys.argv[1]
    if action == "schedule":
        for a in ("fit", *variants):
            if (out / (a+".json")).is_file():
                continue
            with (here / (a+".log")).open("ab") as log:
                subprocess.run([sys.executable,"-u",__file__,a],check=True,stdout=log,stderr=subprocess.STDOUT)
        compare()
    elif action == "fit":
        fit()
    elif action in variants:
        examine(action)
    else:
        raise SystemExit("Unknown arm")

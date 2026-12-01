"""Measure where sampling loses full runs using four paired, frozen-policy action-selection modes."""
import errno
import hashlib
import inspect
import json
import os
import shutil
import sys
import threading
import time
from pathlib import Path

PROJECT_ROOT = Path(
    os.environ.get("FORESTCRAFT_PROJECT_ROOT") or Path(__file__).resolve().parents[5]
).expanduser().resolve()

w = Path(__file__).resolve().parent
root = PROJECT_ROOT
run = root / "python/runs/forestcraft_colab"
out = run / "performance_5000/learning-diagnostics"
lab = w / "decision-modes"
lab.mkdir(exist_ok=True)
spec = json.loads((w.parent / "glade-lesson/g4-release.json").read_text())
image = Path(spec["directory"]) / "extracted"
game = image / "game-v0.114.0"
os.environ.update(STS2_GAME_DIR=str(game / "game/v0.114.0"), STS2_DOTNET=str(image/"dotnet/dotnet"),
                  STS2_DLL=str(game/"engine/Sts2Headless/bin/Release/net9.0/Sts2Headless.dll"),
                  DOTNET_EnableWriteXorExecute="0", DOTNET_TieredPGO="1",
                  STS2_VOCAB=str(game/"engine/catalog/vocab.txt"),
                  STS2_NO_DOWNSIDE_RELICS=str(game/"engine/catalog/no_downside_relics.txt"))
sys.path.insert(0, str(game/"python"))
import torch
from sts2rl import evaluator
from sts2rl.archetypes import FORESTCRAFT_INITIAL_4
from sts2rl.config import TrainConfig
from sts2rl.model import PolicyValueNet, load_state


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def save(file, value):
    tmp = file.with_suffix(".writing")
    tmp.write_text(json.dumps(value, indent=2)+"\n")
    tmp.replace(file)


def prepare():
    design = out/"decision-modes-design.json"
    if design.exists():
        return json.loads(design.read_text())
    pin = lab/"raw-policy.pt"
    if not pin.exists():
        try:
            os.link(run/"latest.pt", pin)
        except OSError as e:
            if e.errno != errno.EXDEV:
                raise
            temp = pin.with_suffix(".building")
            shutil.copyfile(run/"latest.pt", temp)
            temp.replace(pin)
    checkpoint = torch.load(pin, weights_only=False, mmap=True, map_location="cpu")
    recipe = dict(version=checkpoint["version"], steps=checkpoint["total_steps"], checkpoint=sha(pin),
                  policy="raw", native=spec["native"], source=sha(game/"python/sts2rl/evaluator.py"),
                  seeds=[f"FOREST-DIAG-DECISION-{j:03d}" for j in range(32)],
                  arms=["sample-both","greedy-combat","greedy-macro","greedy-both"],
                  archetypes=list(FORESTCRAFT_INITIAL_4), ascension=10, at=time.time())
    assert sha(Path(os.environ["STS2_DLL"])) == recipe["native"]
    save(design, recipe)
    return recipe


def diagnostic_play():
    # Change only the split between sampled and greedy actions. Keep official native transitions,
    # terminal conditions, caps and outcome accounting intact on these independent seeds.
    src = inspect.getsource(evaluator.play)
    start = src.index('            if pol.get("temp") or explore:')
    end = src.index('            for k, (i, a) in enumerate(zip(ids, acts)):', start)
    hook = '''
            modes_probs = torch.softmax(logits.float(), -1).cpu().numpy().astype(np.float64)
            for k, i in enumerate(ids):
                row = modes_probs[k, :obs[i].num_actions]
                macro = is_macro(obs[i])
                last = pol["counter"]
                label = "macro" if macro else "combat"
                last[label][0] += 1
                last[label][1] += int(int(np.argmax(row)) != int(acts[k]))
                if pol["arm"] in ("greedy-both", "greedy-"+label):
                    continue
                if not (pol["arm"]=="greedy-macro-explore" and macro):
                    acts[k] = int(rng.choice(len(row), p=row/row.sum()))
                if macro and pol["arm"]!="sample-clean" and explore and (changed := explore_choice(obs[i], acts[k], vocab, explore, rng)) is not None:
                    acts[k] = changed[1]
'''
    ns = dict(vars(evaluator))
    exec(compile(src[:start]+hook+src[end:], "forestcraft_split_sampling_diagnostic", "exec"), ns)
    return ns["play"]


def arm_run(arm):
    recipe = prepare()
    extra=("sample-clean","greedy-macro-explore")
    assert arm in [*recipe["arms"],*extra] and recipe["source"] == sha(game/"python/sts2rl/evaluator.py")
    if arm in extra and not (out/"decision-modes-exploration-design.json").is_file():
        save(out/"decision-modes-exploration-design.json",dict(checkpoint=recipe["checkpoint"],seeds=recipe["seeds"],
             added=list(extra),reference=["sample-both","greedy-macro"],native=recipe["native"],
             training_exploration="original macro choice-swap probabilities",time=time.time()))
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    cfg = TrainConfig.from_args(["--config",str(run/"config.json")])
    blob = torch.load(lab/"raw-policy.pt",weights_only=False,map_location="cpu",mmap=True)
    assert blob["version"] == recipe["version"]
    net = PolicyValueNet(cfg.model).eval()
    load_state(net,blob["state"])
    del blob
    play = diagnostic_play()
    records = out/("decision-modes-"+arm+".jsonl")
    completed = {json.loads(line)["seed"] for line in records.read_text().splitlines()} if records.exists() else set()
    caps = dict(run=cfg.max_steps_run, combat=cfg.max_steps_combat, fight=cfg.max_steps_fight)
    with torch.inference_mode():
        for j, seed in enumerate(recipe["seeds"]):
            if seed in completed:
                continue
            req = dict(mode="run",character=cfg.character,ascension=10,seed=seed,archetypes=recipe["archetypes"],
                       tag=j,snapshots=True,route_summary=cfg.route_summary,**cfg.cut_flags(evaluating=True))
            if cfg.manual_gold_start is not None and recipe["version"] >= cfg.manual_gold_start+cfg.manual_gold_span:
                req["auto_gold"] = False
            tasks = iter([(req,evaluator.MODE_RUN,"run")])
            counter = dict(macro=[0,0],combat=[0,0])
            options = dict(merge=True, arm=arm, seed=938140+j, explore=cfg.explore_probs, counter=counter)
            row, = play(net,"cpu",lambda:next(tasks,None),1,threading.Event(),caps=caps,version=recipe["version"],
                        policy=options,time_cap=cfg.eval_time_cap)
            assert row["seed"] == seed and row["archetypes"] == recipe["archetypes"]
            result = dict(arm=arm,seed=seed,version=recipe["version"],win=bool(row["win"]),
                          floor=row["floor"],act=row["act"],stuck=row["stuck"],decisions=counter)
            with records.open("a") as stream:
                stream.write(json.dumps(result)+"\n")
            print(arm,seed,result["floor"],result["win"],flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "prepare":
        print(prepare()["version"])
    else:
        arm_run(sys.argv[1])

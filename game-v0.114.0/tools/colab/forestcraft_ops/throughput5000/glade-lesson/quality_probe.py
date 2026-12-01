"""Evaluate exact before/after EMA checkpoints on separate Forestcraft A10 seeds."""
import argparse
import errno
import json
import os
import shutil
import statistics
import sys
import threading
import time
from pathlib import Path

from build_roles import w, out, run, record, read, sha

release = read(w/"g4-release.json")
root = Path(release["directory"])/"extracted"
game = root/"game-v0.114.0"
os.environ.update(STS2_DOTNET=str(root/"dotnet/dotnet"), STS2_GAME_DIR=str(game/"game/v0.114.0"),
                  STS2_DLL=str(game/"engine/Sts2Headless/bin/Release/net9.0/Sts2Headless.dll"), DOTNET_EnableWriteXorExecute="0",
                  DOTNET_TieredPGO="1", STS2_VOCAB=str(game/"engine/catalog/vocab.txt"),
                  STS2_NO_DOWNSIDE_RELICS=str(game/"engine/catalog/no_downside_relics.txt"))
sys.path.insert(0,str(game/"python"))
import torch
from sts2rl.archetypes import FORESTCRAFT_INITIAL_4
from sts2rl.config import TrainConfig
from sts2rl.evaluator import MODE_RUN, play
from sts2rl.model import PolicyValueNet, load_state


def pin(name):
    dest = w/(name+"-checkpoint.pt")
    if not dest.is_file():
        try:
            os.link(run/"latest.pt",dest)
        except OSError as e:
            if e.errno != errno.EXDEV:
                raise
            tmp = dest.with_suffix(".building")
            shutil.copyfile(run/"latest.pt",tmp)
            tmp.replace(dest)
    return dest


def main(name):
    dest = pin(name)
    checkpoint = torch.load(dest, map_location="cpu", mmap=True, weights_only=False)
    version = checkpoint["version"]
    course = read(run/"archetypes_state.json")
    cfg = TrainConfig.from_args(["--config",str(run/"config.json")])
    assert set(course["focus"]) == set(FORESTCRAFT_INITIAL_4) and cfg.eval_use_ema and cfg.eval_merge_equiv
    assert checkpoint["obs_format"] == 30 and cfg.nostalgic_cards and cfg.full_card_pool
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    net = PolicyValueNet(cfg.model).eval()
    states = {k:checkpoint["ema"].get(k,v).to(v.dtype) for k,v in checkpoint["state"].items()}
    assert len(checkpoint["ema"]) == 162 and len(states) == 163
    load_state(net,states)
    seeds = [f"FOREST-LESSON-OUTCOME-{i:03d}" for i in range(48)]
    design = dict(version=version, steps=checkpoint["total_steps"], checkpoint_sha256=sha(dest), native=release["native"],
                  seeds=seeds, archetypes=list(FORESTCRAFT_INITIAL_4), weights="ema", ascension=10, time=time.time())
    del checkpoint, states
    record(name+"-exam-design", design)
    rows=full_runs(net,cfg,design,out/(name+"-runs.jsonl"))
    record(name+"-exam",dict(**design,wins=sum(r["win"] for r in rows),runs=len(rows),stuck=sum(r["stuck"] for r in rows),
           mean_floor=statistics.mean(r["floor"] for r in rows),act3=sum(r["act"]>=2 for r in rows)))


def full_runs(net,cfg,design,path,envs=3):
    seeds=design["seeds"]
    version=design["version"]
    def load_rows():
        return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []
    seen = {r["seed"] for r in load_rows()}
    jobs = []
    for tag,seed in enumerate(seeds):
        if seed in seen:
            continue
        req = dict(mode="run",character=cfg.character,ascension=10,seed=seed,tag=tag,archetypes=design["archetypes"],
                   snapshots=True,route_summary=cfg.route_summary,**cfg.cut_flags(evaluating=True))
        if cfg.manual_gold_start is not None and version>=cfg.manual_gold_start+cfg.manual_gold_span:
            req["auto_gold"]=False
        jobs.append((req,MODE_RUN,"run"))
    def result(row):
        assert row["seed"] in seeds and row["seed"] not in seen and row["archetypes"]==design["archetypes"]
        seen.add(row["seed"])
        with path.open("a") as stream:
            stream.write(json.dumps(dict(version=version,seed=row["seed"],win=bool(row["win"]),act=row["act"],
                                         floor=row["floor"],stuck=row["stuck"],finished=row["finished"]))+"\n")
    if jobs:
        iterator=iter(jobs)
        with torch.inference_mode():
            play(net,"cpu",lambda:next(iterator,None),envs,threading.Event(),version=version,
                 caps=dict(run=cfg.max_steps_run,combat=cfg.max_steps_combat,fight=cfg.max_steps_fight),
                 policy={"merge":True},time_cap=cfg.eval_time_cap,on_result=result)
    rows=load_rows()
    assert len(rows)==len(seeds)==len(seen) and all(r["version"]==version for r in rows)
    return rows


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("arm",choices=["before","after"])
    main(parser.parse_args().arm)

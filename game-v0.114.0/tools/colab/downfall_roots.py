"""Record native Forestcraft boss-entry roots before their outcomes are used."""
from __future__ import annotations

import argparse
import gzip
import json
import os
import sys
import threading
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))

from sts2rl.archetypes import FORESTCRAFT_ID, FORESTCRAFT_INITIAL_4
from sts2rl.downfall import BOSSES_BY_ACT, assessment_cases, checked_root, file_sha256, profession, training_roots


def write_bank(path, value):
    temp = path.with_suffix(".pending")
    temp.write_bytes(gzip.compress(json.dumps(value, separators=(",", ":"), ensure_ascii=False).encode(), mtime=0))
    temp.replace(path)


def source(args):
    import torch
    from sts2rl.config import TrainConfig
    from sts2rl.evaluator import MODE_RUN, play
    from sts2rl.model import PolicyValueNet, load_state

    cfg = TrainConfig.from_args(["--config", str(args.config)])
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    blob = torch.load(args.checkpoint, map_location="cpu", weights_only=False, mmap=True)
    v = blob["version"]
    net = PolicyValueNet(cfg.model).eval()
    load_state(net, {k: blob["ema"].get(k, x).to(x.dtype) for k, x in blob["state"].items()})
    del blob
    design = dict(phase=args.split, version=v, sha256=file_sha256(args.checkpoint), source_games=args.games)
    design_path = args.output.with_suffix(".source.json")
    if design_path.is_file() and json.loads(design_path.read_text()) != design:
        raise ValueError("Previous collection has a different policy or seed schedule")
    design_path.write_text(json.dumps(design) + "\n")
    if args.output.exists():
        with args.output.open("rb+") as out:
            data = out.read()
            out.truncate(data.rfind(b"\n") + 1)
    done = {r["tag"] for r in map(json.loads, args.output.read_text().splitlines())} if args.output.exists() else set()
    choices = iter(i for i in range(args.games) if i not in done)

    def next_task():
        idx = next(choices, None)
        if idx is None:
            return None
        req = dict(mode="run", character=FORESTCRAFT_ID, ascension=10, snapshots=True,
                   archetypes=list(FORESTCRAFT_INITIAL_4), seed=f"DWF-ROOT-{args.split.upper()}-{v}-{idx:04d}",
                   route_summary=cfg.route_summary, tag=idx, **cfg.cut_flags(evaluating=True))
        if cfg.manual_gold_start is not None and v >= cfg.manual_gold_start + cfg.manual_gold_span:
            req["auto_gold"] = False
        return req, MODE_RUN, "run"

    with args.output.open("a") as out:
        def record(game):
            roots = []
            for act in range(3):
                boss = game.get(f"boss{act + 1}")
                if boss:
                    root = dict(act=act, source_seed=game["seed"], player_snapshot=boss["snap"])
                    checked_root(root)
                    roots.append(root)
            # Schedule membership depends on the pre-boss states and the original seed order.
            out.write(json.dumps(dict(tag=game["tag"], seed=game["seed"], roots=roots,
                                      stuck=game["stuck"]), separators=(",", ":")) + "\n")
            out.flush()
            print(f'{game["tag"]} {game["seed"]} acts={[r["act"] + 1 for r in roots]}', flush=True)

        with torch.inference_mode():
            play(net, "cpu", next_task, args.envs, threading.Event(), on_result=record, version=v,
                 caps=dict(run=cfg.max_steps_run, combat=cfg.max_steps_combat, fight=cfg.max_steps_fight),
                 policy=dict(merge=cfg.eval_merge_equiv, boss_snaps=True, boss3_snap=True),
                 time_cap=cfg.eval_time_cap)


def read_source(path):
    return sorted(map(json.loads, path.read_text().splitlines()), key=lambda row: row["tag"])


def seal(args):
    if args.train_source is not None:
        train = [root for row in read_source(args.train_source) for root in row["roots"]]
        if args.act3_training is not None:
            for line in args.act3_training.read_text().splitlines():
                row = json.loads(line)
                if "boss3" in row:
                    train.append(dict(act=2, source_seed=row["seed"], player_snapshot=row["boss3"]["snap"]))
        if len(set(map(checked_root, train))) != len(train):
            raise ValueError("Duplicate training snapshots")
        write_bank(args.train_out, dict(kind="training", roots=train))
    print("Training roots by act", [len(group) for group in training_roots(args.train_out)])
    if args.eval_source is None:
        return

    # Select before measuring Downfall performance. The three rounds use disjoint source worlds.
    groups = [[], [], []]
    for game in read_source(args.eval_source):
        groups[game["tag"] % 3].extend(game["roots"])
    rounds = []
    for k, group in enumerate(groups, start=1):
        roots = [[r for r in group if r["act"] == act] for act in range(3)]
        if min(map(len, roots)) < 10:
            raise ValueError(f"Round {k} needs more independent Act 3 entries: {[len(x) for x in roots]}")
        rows = []
        for act, bosses in enumerate(BOSSES_BY_ACT):
            for j, boss in enumerate(bosses):
                for rep in range(10):
                    root = roots[act][(7 * j + rep) % len(roots[act])]
                    rows.append(dict(encounter=boss, root=root, seed=f"DWF-EXAM-{k}-{act}-{j}-{rep}"))
        for j, boss in enumerate(BOSSES_BY_ACT[2]):
            others = [x for x in BOSSES_BY_ACT[2] if profession(x) != profession(boss)]
            for rep in range(2):
                rows.append(dict(encounter=boss, root=roots[2][(7 * j + rep) % len(roots[2])],
                                 next_encounter=others[(j + rep) % len(others)], seed=f"DWF-EXAM-{k}-CHAIN-{j}-{rep}"))
        rounds.append(rows)
    write_bank(args.eval_out, dict(kind="assessment", rounds=rounds))
    assessment_cases(args.eval_out, args.train_out)
    print("Assessment", [len(rows) for rows in rounds], file_sha256(args.eval_out))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(required=True)
    collect = sub.add_parser("collect")
    collect.add_argument("--split", required=True, choices=("train", "heldout"))
    collect.add_argument("--config", required=True, type=Path)
    collect.add_argument("--checkpoint", required=True, type=Path)
    collect.add_argument("--output", required=True, type=Path)
    collect.add_argument("--games", required=True, type=int)
    collect.add_argument("--threads", default=2, type=int)
    collect.add_argument("--envs", default=8, type=int)
    collect.set_defaults(run=source)
    make = sub.add_parser("seal")
    make.add_argument("--train-source", type=Path, help="Omit to keep the existing training bank")
    make.add_argument("--act3-training", type=Path)
    make.add_argument("--eval-source", type=Path)
    make.add_argument("--train-out", required=True, type=Path)
    make.add_argument("--eval-out", type=Path)
    make.set_defaults(run=seal)
    args = cli.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()

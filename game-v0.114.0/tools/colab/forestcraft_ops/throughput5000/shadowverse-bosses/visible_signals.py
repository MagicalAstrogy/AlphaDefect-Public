"""Measure whether changing a visible boss-panel field reaches the frozen policy's legal action scores."""
import copy
import json
import os
import sys
from pathlib import Path

from package_course import here, package, read, record, run, sha

release = read(here / "g4-release.json")
image = package.tree("g4", release)
project = image / "game-v0.114.0"
os.environ.update(STS2_DOTNET=str(image / "dotnet/dotnet"), STS2_GAME_DIR=str(project / "game/v0.114.0"),
                  STS2_DLL=str(project / "engine/Sts2Headless/bin/Release/net9.0/Sts2Headless.dll"),
                  STS2_VOCAB=str(project / "engine/catalog/vocab.txt"), DOTNET_EnableWriteXorExecute="0", DOTNET_TieredPGO="1")
sys.path.insert(0, str(project / "python"))
import numpy as np
import torch
from sts2env import Sts2Env
from sts2env.protocol import ActionKind, TokenKind as K, Zone
from sts2rl.archetypes import FORESTCRAFT_ID, FORESTCRAFT_INITIAL_4
from sts2rl.config import TrainConfig
from sts2rl.features import Ragged, collate_ragged
from sts2rl.model import PolicyValueNet
from sts2rl.tpu_actor import padded_batch


def perturbations(o, vocab):
    tokens, feats = o.tok_ints, o.tok_feats
    enemy = tokens[:, 2] == Zone.ENEMY
    def rows(kind):
        return np.flatnonzero(enemy & (tokens[:, 0] == kind))
    def bump(row, col, delta=1):
        changed = copy.copy(o)
        changed.tok_feats = feats.copy()
        changed.tok_feats[row, col] += delta
        return changed

    summary = [i for i in rows(K.OPTION) if feats[i, 4] > 0 and feats[i, 0] >= 0]
    if summary:
        for label, col in (("energy", 0), ("EP", 1), ("SEP", 2)):
            yield label, bump(summary[0], col)
    hand = rows(K.CARD)
    if len(hand):
        yield "card_cost", bump(hand[0], 0)
        hits = [i for i in hand if feats[i, 8] > 0]
        if hits:
            yield "preview_damage", bump(hits[0], 8, 3)
        if any(tokens[i, 1] != tokens[hand[0], 1] for i in hand):
            second = next(i for i in hand if tokens[i, 1] != tokens[hand[0], 1])
            changed = copy.copy(o)
            changed.tok_feats = feats.copy()
            changed.tok_feats[[hand[0], second], 5] = feats[[second, hand[0]], 5]
            yield "display_order", changed
    for i in rows(K.POWER):
        if vocab[tokens[i, 1]].startswith("CARD.") and feats[i, 1] > 0:
            yield "remaining_copies", bump(i, 1)
            break
    for name, kind in (("relic_counter", K.RELIC), ("crest_countdown", K.ORB)):
        entries = rows(kind)
        if len(entries):
            yield name, bump(entries[0], 0)


def main():
    torch.set_num_threads(1)
    cfg = TrainConfig.from_args(["--config", str(run / "config.json")])
    policy = PolicyValueNet(cfg.model).eval()
    weights = run / "best/v30124.pt"
    policy.load_state_dict(torch.load(weights, map_location="cpu", mmap=True, weights_only=True), strict=True)
    names = {"energy", "EP", "SEP", "card_cost", "preview_damage", "display_order", "remaining_copies", "relic_counter", "crest_countdown"}
    results = {name: [] for name in sorted(names)}
    largest_pad_error = 0.
    with Sts2Env() as engine, torch.inference_mode():
        vocab = engine.vocab()
        for build in read(here / "exercise.json")["rows"]:
            seen = set()
            o = engine.reset_combat(dict(character=FORESTCRAFT_ID, archetypes=FORESTCRAFT_INITIAL_4, seed="BOSS-STRESS-0",
                ascension=10, act=build["act"], encounter=build["name"], shadowverse_bosses=True, max_hp=1500, hp=1500))
            for step in range(100):
                assert not o.stuck
                if o.done: break
                pairs = [(k, changed) for k, changed in perturbations(o, vocab) if k not in seen and o.num_actions >= 2]
                if pairs:
                    frames = [o] + [changed for _, changed in pairs]
                    batch = collate_ragged(Ragged.from_obs(frames, np.zeros(len(frames), dtype=np.int64)))
                    logits = policy.forward_all(batch.to("cpu"))[0][:, :o.num_actions]
                    padded = policy.forward_all(padded_batch(batch, 16).to("cpu") | {"padded_actor": True})[0][:len(frames), :o.num_actions]
                    torch.testing.assert_close(logits, padded, rtol=1e-4, atol=1e-4)
                    largest_pad_error = max(largest_pad_error, float((padded - logits).abs().max()))
                    for j, (name, _) in enumerate(pairs, 1):
                        delta = logits[j] - logits[0]
                        # Remove the constant shift to measure a change in the relative legal action preferences.
                        span = float(delta.max() - delta.min())
                        results[name].append(dict(encounter=build["name"], step=step, legal=o.num_actions, score_span=span))
                        seen.add(name)
                if seen == names: break
                ends = np.flatnonzero(o.cand_ints[:, 0] == ActionKind.END_TURN)
                o = engine.step(int(ends[0]) if len(ends) else 0)
    assert all(any(r["score_span"] > 1e-6 for r in rows) for rows in results.values())
    record("visible-signals", dict(version=30124, weights_sha256=sha(weights), native=release["native"],
           padded_cpu_max_error=largest_pad_error, comparison="range of changes in legal action logits", signals=results))


if __name__ == "__main__":
    main()

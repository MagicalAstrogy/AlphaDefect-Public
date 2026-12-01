"""Read native Forestcraft sample frames, compare visible previews to their immediate successors."""
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import struct
import sys

import numpy as np

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parent / "glade-lesson"))
from build_roles import read, save, sha, run

release = read(here.parent / "glade-lesson/g4-release.json")
game = Path(release["directory"]) / "extracted/game-v0.114.0"
sys.path.insert(0, str(game / "python"))
from sts2env.protocol import ActionKind, DecisionKind, TokenKind, Zone
from sts2rl import bridge

words = (game / "engine/catalog/vocab.txt").read_text().splitlines()
out = run / "performance_5000/learning-diagnostics"


def native_frames(label):
    folder = here / "step-size" / label
    cohort = read(folder / "cohort.json")
    counts = Counter()
    offered, selected, states, misses = Counter(), Counter(), Counter(), Counter()
    cards = defaultdict(Counter)
    examples = {}
    for entry in cohort["files"]:
        frame = (folder / entry["file"]).read_bytes()
        assert hashlib.sha256(frame).hexdigest() == entry["sha"] and frame[:4] == bridge.MAGIC
        h, b = struct.unpack_from("<QQ", frame, 4)
        assert h + b + 20 == len(frame)
        kind, rank, message = bridge.decode(frame[20:20+h], frame[20+h:])
        rg = message["ragged"]
        assert kind == "traj" and rank == 0 and len(rg) == entry["rows"] and (rg.header[:,0] == 30).all()
        for i in range(len(rg)):
            counts["rows"] += 1
            if rg.header[i,1] != DecisionKind.COMBAT:
                continue
            counts["combat_decisions"] += 1
            t0,t1 = rg.tok_off[i:i+2]
            c0,c1 = rg.cand_off[i:i+2]
            ti, tf = rg.tok_ints[t0:t1], rg.tok_feats[t0:t1]
            ci, cf = rg.cand_ints[c0:c1], rg.cand_feats[c0:c1]
            j = message["actions"][i]
            action, source, target = map(int, ci[j,:3])
            offered.update(ActionKind(int(v)).name for v in np.unique(ci[:,0]))
            selected[ActionKind(action).name] += 1
            mods = ti[:,1][(ti[:,0] == TokenKind.POWER) & (ti[:,3] >= 0)]
            states.update({words[int(v)] for v in mods if words[int(v)].startswith("CARDMOD:")})
            if action != ActionKind.PLAY_CARD or source < 0 or i+1 == len(rg):
                continue
            next_h = rg.header[i+1]
            if not (next_h[1] == DecisionKind.COMBAT and next_h[7] == rg.header[i,7] and next_h[13] == rg.header[i,13]+1):
                continue
            ty, tz = rg.tok_off[i+1:i+3]
            nti, ntf = rg.tok_ints[ty:tz], rg.tok_feats[ty:tz]
            current = np.flatnonzero((ti[:,0] == TokenKind.CREATURE) & (ti[:,2] == Zone.ENEMY) & (tf[:,3] == 1))
            following = np.flatnonzero((nti[:,0] == TokenKind.CREATURE) & (nti[:,2] == Zone.ENEMY) & (ntf[:,3] == 1))
            if len(current) != 1 or len(following) != 1:
                continue
            a, z = current[0], following[0]
            if ti[a,1] != nti[z,1] or tf[a,1] != ntf[z,1] or tf[a,2] or ntf[z,2]:
                continue
            hp_change = int(tf[a,0] - ntf[z,0])
            card = words[int(ti[source,1])]
            rec = cards[card]
            rec["paired"] += 1
            if cf[j,6] == 0 and hp_change > 0:
                rec["zero_preview_then_hp_loss"] += 1
                misses[card] += 1
                examples.setdefault(card, dict(file=entry["file"], row=i, version=cohort["version"],
                    selected=int(j), enemy=words[int(ti[a,1])], target=int(target), before_hp=int(tf[a,0]),
                    after_hp=int(ntf[z,0]), preview=float(cf[j,6]), mode=int(message["mode"])))
            if cf[j,6] > 0 and hp_change == 0:
                rec["positive_preview_then_no_hp_loss"] += 1
    assert counts["rows"] == cohort["rows"]
    return dict(cohort_sha=sha(folder / "cohort.json"), version=cohort["version"], counts=counts,
                offered_frames=offered, chosen_actions=selected, observed_card_mod_frames=states,
                single_enemy_same_room_previews=cards, most_frequent_zero_preview_hp_losses=misses.most_common(25),
                examples=examples)


def macro_intake():
    bands = [(1200,2399), (3600,4799), (6000,7199), (8400,9599), (10000,10999),
             (11161,11760), (12185,12360)]
    rows = [dict(updates=0, arrived=Counter(), used=Counter(), deferred=0) for _ in bands]
    with (run / "log.jsonl").open() as stream:
        for line in stream:
            if not line.endswith("\n"):
                continue
            v = json.loads(line)
            for (lo,hi), rec in zip(bands,rows):
                if lo <= v["version"] <= hi:
                    rec["updates"] += 1
                    rec["deferred"] += v["macro_deferred"]
                    rec["arrived"].update({k:t[0] for k,t in v["run_fresh_kind"].items()})
                    rec["used"].update({k:t[0] for k,t in v["macro_eff"].items()})
    for (lo,hi), rec in zip(bands,rows):
        assert rec["updates"] == hi-lo+1 and sum(rec["used"].values()) == rec["deferred"]
        rec.update(versions=[lo,hi], admitted_to_arrived=rec["deferred"]/sum(rec["arrived"].values()))
    return rows


if __name__ == "__main__":
    saved = dict(native=release["native"], cohorts={v:native_frames(v) for v in ("train","holdout")},
                 macro_intake=macro_intake(),
                 preview_measure="One surviving enemy of unchanged model and maximum HP, zero block before and after, consecutive combat frames. Other card effects, powers, and relics can also cause HP loss.",
                 macro_measure="Window counts of eligible joined macro rows divided by arrived macro decisions. A run's segments can straddle window boundaries.")
    save(out / "native-decisions.json", saved)

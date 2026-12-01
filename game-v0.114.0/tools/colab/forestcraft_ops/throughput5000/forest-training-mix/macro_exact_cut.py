"""Measure which full-chain PPO targets are already determined before a run ends."""
import os
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import struct
import sys
from types import SimpleNamespace

import numpy as np

PROJECT_ROOT = Path(
    os.environ.get("FORESTCRAFT_PROJECT_ROOT") or Path(__file__).resolve().parents[5]
).expanduser().resolve()

here = Path(__file__).resolve().parent
root = PROJECT_ROOT
sys.path.insert(0, str(root / "python"))
from sts2rl import bridge
from sts2rl.train import gae_macro, macro_defer


def audit(folder):
    manifest = (folder / "cohort.json").read_bytes()
    cohort = json.loads(manifest)
    cfg = SimpleNamespace(macro_seg_adv=False, macro_defer_lag=12, macro_lam=0.95)
    pending = {}
    series = defaultdict(list)
    counts = Counter()
    acts = np.zeros((3, 2), dtype=int)
    leads = []
    for record in cohort["files"]:
        if record["mode"] != 1:
            continue
        body = (folder / record["file"]).read_bytes()
        assert hashlib.sha256(body).hexdigest() == record["sha"] and body[:4] == bridge.MAGIC
        h, b = struct.unpack_from("<QQ", body, 4)
        assert h + b + 20 == len(body)
        kind, _, item = bridge.decode(body[20:20+h], body[20+h:])
        assert kind == "traj"
        idx = np.flatnonzero(item["macro"])
        totals = np.r_[0., np.cumsum(item["rewards"], dtype=np.float64)]
        forced = item["forced"][idx] if item.get("forced") is not None else np.zeros(len(idx), bool)
        data = (item["values"][idx], (totals[np.r_[idx[1:], item["len"]]] - totals[idx]).astype(np.float32)
                if len(idx) else np.empty(0, np.float32), forced,
                item["ragged"].header[idx, 6], item["ragged"].header[idx, 13],
                float(item["t_send"]))
        pieces = series[item["gid"]]
        pieces.append(data)
        item["fresh"] = np.ones(item["len"], bool)
        target = macro_defer(item, pending, cohort["version"], cfg)
        if item.get("segment"):
            assert target is None
            continue
        del series[item["gid"]]
        if not any(len(piece[0]) for piece in pieces):
            assert target is None
            continue
        values, rewards, cuts, chapters, steps = [np.concatenate([p[i] for p in pieces]) for i in range(5)]
        np.testing.assert_array_equal(steps, target["ragged"].header[:, 13])
        assert target["macro_outcome"] in ("win", "loss", "stuck")
        counts["runs"] += 1
        counts["wins"] += target["macro_outcome"] == "win"
        counts["macro_rows"] += len(values)
        emitted = seen = 0
        for pi, piece in enumerate(pieces):
            n = len(piece[0])
            stop = seen + n
            terminal = pi == len(pieces) - 1
            available_cuts = np.flatnonzero(piece[2])
            if terminal:
                end = len(values)
            elif len(available_cuts):
                # A forced action's own return still needs its future. Earlier
                # actions bootstrap at this state's original behavior value.
                end = seen + int(available_cuts[-1])
            else:
                end = emitted
            assert emitted <= end <= stop
            if end > emitted:
                sl = slice(emitted, end)
                count = end - emitted
                adv = np.zeros(count, np.float32)
                ret = np.zeros_like(adv)
                boot = 0.0 if terminal else float(values[end])
                gae_macro(values[sl], rewards[sl], np.ones(count, bool), cfg.macro_lam, adv, ret, cuts[sl], boot)
                np.testing.assert_array_equal(adv, target["adv"][sl])
                np.testing.assert_array_equal(ret, target["ret"][sl])
                by_act = np.bincount(chapters[sl], minlength=3)
                acts[:, 0] += by_act
                if not terminal:
                    acts[:, 1] += by_act
                    counts["early_rows"] += count
                    counts["early_chunks"] += 1
                    leads.extend([pieces[-1][5] - piece[5]] * count)
            seen, emitted = stop, end
        assert emitted == len(values)
    return dict(manifest_sha256=hashlib.sha256(manifest).hexdigest(), counts=dict(counts),
                total_and_early_rows_by_act=acts.tolist(), incomplete_games=len(series),
                local_send_advantage_seconds=np.quantile(leads, [0, .5, .9, 1]).tolist() if leads else [],
                exact_advantages_and_returns=True)


if __name__ == "__main__":
    result = {group: audit(here / "step-size" / group) for group in ("train", "holdout")}
    result["scope"] = ("Frozen local v10865 actor, native full runs. Timing is actor send time. "
                       "The run did not measure admission under the production version clock.")
    dest = root / "python/runs/forestcraft_colab/performance_5000/learning-diagnostics/macro-exact-cuts.json"
    tmp = dest.with_suffix(".writing")
    tmp.write_text(json.dumps(result, indent=2) + "\n")
    tmp.replace(dest)
    print(json.dumps(result))

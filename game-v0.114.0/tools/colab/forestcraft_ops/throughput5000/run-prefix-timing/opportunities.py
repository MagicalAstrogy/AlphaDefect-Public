"""Measure earlier dispatch opportunities in the two preserved native actor captures."""
import os
from collections import Counter
import hashlib
import json
from pathlib import Path
import statistics
import struct
import sys

import numpy as np

PROJECT_ROOT = Path(
    os.environ.get("FORESTCRAFT_PROJECT_ROOT") or Path(__file__).resolve().parents[5]
).expanduser().resolve()

here = Path(__file__).resolve().parent
project = PROJECT_ROOT
sys.path.insert(0, str(project / "python"))
from sts2env.protocol import ActionKind, DecisionKind, TokenKind, Zone
from sts2rl import bridge, train


def candidates(item):
    """Reconstruct the actor's pending potion reservations before each native action."""
    frames = item["ragged"]
    last_count = None
    outstanding = 0
    eligible = []
    blocked = 0
    for i, (command, forced, macro) in enumerate(zip(item["actions"], item["forced"], item["macro"])):
        tokens = frames.tok_ints[frames.tok_off[i]:frames.tok_off[i+1]]
        count = np.count_nonzero((tokens[:, 0] == TokenKind.POTION) & (tokens[:, 2] == Zone.ALLY))
        if last_count is not None and count > last_count:
            outstanding = max(0, outstanding - (count - last_count))
        last_count = count
        if frames.header[i, 1] == DecisionKind.MAP:
            outstanding = 0
        if forced and macro:
            if outstanding:
                blocked += 1
            else:
                eligible.append(i)
        action = frames.cand_ints[frames.cand_off[i] + command, 0]
        outstanding += int(action == ActionKind.DISCARD_POTION)
    return eligible, blocked


def check_targets(item, cuts):
    values = item["values"]
    rewards = item["rewards"]
    forced = item["forced"]
    macro = item["macro"]
    boot = float(item["boot"])

    def targets(start, end, end_value):
        rows = slice(start, end)
        adv, ret = train.gae(values[rows], rewards[rows], 1., .95, (forced & macro)[rows], end_value)
        train.gae_macro(values[rows], rewards[rows], macro[rows], .95, adv, ret, forced[rows], end_value)
        return adv, ret

    expected = targets(0, len(values), boot)
    bounds = [0, *cuts, len(values)]
    pieces = [targets(a, b, float(values[b]) if b < len(values) else boot) for a, b in zip(bounds, bounds[1:])]
    for i in range(2):
        np.testing.assert_array_equal(np.concatenate([p[i] for p in pieces]), expected[i])


def capture(name):
    folder = here.parent / "forest-training-mix/step-size" / name
    manifest = (folder / "cohort.json").read_bytes()
    cohort = json.loads(manifest)
    run_items = 0
    run_rows = 0
    thresholds = (1, 16, 32, 48)
    saved = {k: [] for k in thresholds}
    portions = {k: Counter() for k in thresholds}
    for rec in cohort["files"]:
        if rec["mode"] != 1:
            continue
        raw = (folder / rec["file"]).read_bytes()
        assert hashlib.sha256(raw).hexdigest() == rec["sha"] and raw[:4] == bridge.MAGIC
        head, payload = struct.unpack_from("<QQ", raw, 4)
        assert len(raw) == 20 + head + payload
        kind, _, item = bridge.decode(raw[20:20+head], raw[20+head:])
        n = item["len"]
        assert kind == "traj" and item["mode"] == 1 and n == rec["rows"]
        assert np.all(item["vers"] == cohort["version"])
        allowed, blocked = candidates(item)
        run_items += 1
        run_rows += n
        for minimum in thresholds:
            cuts = []
            start = 0
            stats = portions[minimum]
            for i in allowed:
                if i - start < minimum:
                    continue
                cuts.append(i)
                saved[minimum].extend([n - i] * (i - start))
                stats["combat_rows_dispatched_earlier"] += int((~item["macro"][start:i]).sum())
                stats["macro_rows_dispatched_earlier"] += int(item["macro"][start:i].sum())
                stats["added_packets"] += 1
                start = i
            stats["pending_discard_exclusions"] += blocked
            check_targets(item, cuts)
    options = {k: dict(portions[k], all_run_rows=run_rows, original_run_packets=run_items,
                       moved_fraction=len(saved[k])/run_rows,
                       median_lead_in_decisions=statistics.median(saved[k]) if saved[k] else 0,
                       avg_lead_per_original_run_row=sum(saved[k])/run_rows) for k in thresholds}
    return dict(capture=hashlib.sha256(manifest).hexdigest(), version=cohort["version"], seed=cohort["seed"],
                all_native_rows=cohort["rows"], options=options)


if __name__ == "__main__":
    result = {name: capture(name) for name in ("train", "holdout")}
    result["scope"] = ("Native actor messages at one frozen policy version. Amounts are decision counts. "
                       "Effective optimizer intake under distributed scheduling requires a field observation.")
    for directory in (here, project / "python/runs/forestcraft_colab/performance_5000" / here.name):
        directory.mkdir(exist_ok=True, parents=True)
        temp = directory / "opportunities.pending"
        temp.write_text(json.dumps(result, indent=2) + "\n")
        temp.replace(directory / "opportunities.json")
    print(json.dumps({k: v["options"][32] for k, v in result.items() if isinstance(v, dict)}))

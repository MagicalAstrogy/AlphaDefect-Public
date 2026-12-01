"""Measure actual on-arrival rejections and completed-game macro intake on both direct routes."""
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import sys

here = Path(__file__).resolve().parent
t = here.parent
sys.path.insert(0, str(t / "glade-lesson"))
from lesson_field import training_rows, run


def measure(window):
    lo, hi = window["range"]
    sums = defaultdict(lambda: [[0] * 6 for _ in range(3)])
    ranked = defaultdict(Counter)
    updates = 0
    for z in training_rows(lo,hi):
        assert z["epochs"] and not z["nan_skipped"] and z["version"] == lo+updates
        updates += 1
        for rank, (received, stale, _) in z["rank_lag"].items():
            ranked[rank]["received"] += received
            ranked[rank]["stale"] += stale
        for kind, acts in z["macro_cut_intake"].items():
            for a, values in enumerate(acts):
                for col, value in enumerate(values):
                    sums[kind][a][col] += value
    assert updates == hi-lo+1
    stale = sum(v["stale"] for v in ranked.values())
    total = sum(v["received"] for v in ranked.values())
    assert stale == sum(v["stale"] for v in window["contributions"].values())
    assert total == sum(v["received"] for v in window["contributions"].values())
    return dict(versions=[lo,hi], effective_sps=window["valid_sps"], seconds=window["seconds"],
                arrival_rows=total, late_on_arrival=stale, late_ratio=stale/total, late_rows_per_s=stale/window["seconds"],
                macro_intake_for_completed_runs=dict(sums))


if __name__ == "__main__":
    route = t / "tpu-zone-replacement"
    before = json.loads((route / "same-runtime-before-migration.json").read_bytes())["windows"][0]
    after = json.loads((route / "same-zone-direct-window.json").read_bytes())
    result = dict(
        native=json.loads((route / "g4-started.json").read_bytes())["native"],
        previous_route=measure(before), matched_route=measure(after),
        columns=["macro rows in the finished episode","actually selected","would qualify if all held to terminal",
                 "games with rows","games with zero selected","games with zero held-to-terminal eligible"],
        dispatch_probe=hashlib.sha256((here / "opportunities.json").read_bytes()).hexdigest(),
        scope="Arrival counts cover all fourteen sources and include every type of native decision. Deferred macro counts are classified by the actual terminal result and act. The two regimes have the same native release but different hardware placements.")
    for parent in (here,run/"performance_5000"/here.name):
        f=parent/"field-intake.json"
        temp=f.with_suffix(".writing");temp.write_text(json.dumps(result,indent=2)+"\n");temp.replace(f)
    for mode in ("previous_route","matched_route"):
        v=result[mode]
        print(mode, round(v["late_ratio"],4), round(v["late_rows_per_s"],2), v["macro_intake_for_completed_runs"].get("win"))

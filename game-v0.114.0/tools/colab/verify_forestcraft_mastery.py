"""Audit a completed Forestcraft curriculum against its recorded fixed-seed results and frozen weights."""
import argparse
import hashlib
import itertools
import json
from pathlib import Path

ARCHETYPES = ("combo", "fairy", "evolution", "unkilling", "beast", "condemned", "utopia", "natura", "machina", "wood")


def verify(run_dir):
    cfg = json.loads((run_dir / "config.json").read_text())
    state = json.loads((run_dir / "archetypes_state.json").read_text())
    if not (state["mastered"] and state["phase"] == "all_unlocked"):
        raise ValueError("Mastery has not been recorded")
    if set(state["all_archetypes"]) != set(ARCHETYPES) or not (cfg["nostalgic_cards"] and cfg["full_card_pool"]):
        raise ValueError("Unexpected character pool")
    records = [json.loads(line) for line in (run_dir / "eval.jsonl").read_bytes().splitlines() if line]
    by_version = {r["version"]: r for r in records}
    if len(records) != len(by_version):
        raise ValueError("Duplicate evaluation version")
    focus = list(ARCHETYPES[:4])
    rotations = [e for e in state["history"] if e["event"] in ("frontier_rotate", "enter_all_unlocked")]
    if len(rotations) != 7:
        raise ValueError("Incomplete frontier history")

    def check_round(r):
        rows = sorted(r["archetype_results"], key=lambda x: x["tag"])
        if not rows or len(rows) != r["expected_runs"] or len(rows) != r["runs"]:
            raise ValueError("Incomplete evaluation")
        if not all(x["tag"] == k and x["finished"] for k, x in enumerate(rows)):
            raise ValueError("Missing, repeated or interrupted game")
        seeds = cfg["eval_seeds"]
        expected = [seeds[k % len(seeds)] for k in range(len(rows))] if seeds else [f"EVAL{k:03d}" for k in range(len(rows))]
        if [x["seed"] for x in rows] != expected:
            raise ValueError("Fixed seed schedule differs")
        rate = sum(x["win"] for x in rows) / len(rows)
        if abs(rate - r["win_rate"]) > 1e-8 or rate < max(.7, cfg["archetype_rotate_winrate"]):
            raise ValueError("Win rate does not qualify")
        return rows

    for i, event in enumerate(rotations):
        r = by_version[event["version"]]
        if r["archetype_phase"] != "frontier" or any(x["archetypes"] != focus for x in check_round(r)):
            raise ValueError("Frontier round used a different focus")
        if i < 6:
            left, added = focus.pop(0), ARCHETYPES[4 + i]
            focus.append(added)
            if event["moved_to_unlocked"] != left or event["added_to_focus"] != added or event["focus"] != focus:
                raise ValueError("Unexpected frontier rotation")
        elif event["event"] != "enter_all_unlocked":
            raise ValueError("Final focus did not qualify")

    needed = max(3, cfg["archetype_mastery_streak"])
    mix = [r for r in records if r.get("archetype_phase") == "all_unlocked" and r["version"] <= state["mastered_version"]][-needed:]
    if len(mix) != needed or mix[-1]["version"] != state["mastered_version"]:
        raise ValueError("Missing consecutive mastery rounds")
    combinations = set(itertools.combinations(sorted(ARCHETYPES), 4))
    for r in mix:
        rows = check_round(r)
        sets = [tuple(sorted(x["archetypes"])) for x in rows]
        if set(sets) != combinations or len({sets.count(combo) for combo in combinations}) != 1:
            raise ValueError("The round did not cover all 210 combinations equally")
    with (run_dir / "mastered.pt").open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    if digest != mix[-1]["snapshot_sha256"]:
        raise ValueError("Mastered weights differ from the evaluated snapshot")
    return dict(version=state["mastered_version"], sha256=digest, combinations=len(combinations),
                frontier_versions=[e["version"] for e in rotations],
                rounds=[dict(version=r["version"], wins=sum(x["win"] for x in r["archetype_results"]),
                             runs=r["runs"], win_rate=r["win_rate"]) for r in mix])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("run_dir", type=Path)
    args = parser.parse_args()
    print(json.dumps(verify(args.run_dir), indent=2))

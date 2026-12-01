"""Compare actual optimizer intake to terminal-age eligibility on the same completed games."""
import json
import sys
import time

from release_cut import here, t, p, run, origin, read, record, sha

sys.path.insert(0, str(t/"checkpoint-io"))
import field


def policy():
    return read(run/"archetypes_state.json")


def records(path):
    with path.open("rb") as f:
        for line in f:
            if line.endswith(b"\n"):
                yield json.loads(line)


def measure(start, count):
    lo = start["version"] + 25
    hi = lo + count - 1
    logs = {v["version"]:v for v in records(run/"log.jsonl") if lo-1 <= v["version"] <= hi}
    ranks = {v["version"]:v for v in records(run/"native_updates"/start["stage"].split("/")[-1]/"ppo-ranks.jsonl")
             if lo <= v["version"] <= hi}
    if len(logs) != count+1 or len(ranks) != count:
        return None
    stats = {}
    total = selected = early = 0
    for v in range(lo, hi+1):
        row, audit = logs[v], ranks[v]
        assert row["epochs"] == audit["epochs"] > 0 and not row["nan_skipped"] and not audit["nan_skipped"]
        assert audit["rows"] == sum(a["used"] for a in audit["ranks"].values()) == row["total_steps"]-logs[v-1]["total_steps"]
        issued = row["macro_terminal_intake"]
        assert row["macro_deferred"] == sum(act[1] for cohorts in issued.values() for act in cohorts)
        assert row["macro_deferred"] == sum(r["deferred_post_switch"] for r in audit["ranks"].values())
        total += audit["rows"]
        early += sum(act[1] for act in issued.get("cut_prefix", []))
        selected += row["macro_deferred"]
        for outcome, acts in row["macro_cut_intake"].items():
            cohort = stats.setdefault(outcome, [[0]*6 for _ in range(3)])
            for act, values in enumerate(acts):
                arrived, used, held, games, empty, if_held_empty = values
                assert 0 <= held <= arrived and 0 <= used <= arrived
                assert 0 <= empty <= games and 0 <= if_held_empty <= games
                for j, value in enumerate(values):
                    cohort[act][j] += value
    return dict(release=start["release"], pid=start["pid"], range=[lo, hi], updates=count,
                effective=total, seconds=logs[hi]["time"]-logs[lo-1]["time"], selected_macro=selected,
                selected_prefix=early, columns=["arrived","actually_used","eligible_at_terminal",
                "games_with_rows","games_without_used","games_without_terminal_eligible"],
                completed_by_outcome_act=stats, at=time.time())


def main():
    plan = dict(predecessor=origin["release"], intervention="macro_release_at_cut",
                rows="Same behavior observations, action, advantage, return and per-step version as the full chain.",
                field_windows=[200,600,1200,3600], warmup_updates=25,
                comparison="Use actually optimized rows by act of complete games. Apply the original terminal version and lag cap to their actual behavior versions for the within-game timing comparison.",
                evaluation="The canonical fixed-seed EMA exam and all archetype rotation and mastery criteria are unchanged.",
                baseline_sample=sha(p/"terminal-intake-600.json"))
    if (here/"design.json").exists():
        assert read(here/"design.json") == plan
    else:
        record("design",plan)
    while not (here/"g4-started.json").is_file():
        if policy()["mastered"]:
            return
        time.sleep(20)
    start = read(here/"g4-started.json")
    if sys.argv[1] == "field":
        field.main(here,record)
        return
    for n in plan["field_windows"]:
        name = f"completed-intake-{n}"
        while not (here/(name+".json")).is_file():
            status = read(run/"status.json")
            if policy()["mastered"] or (status["version"] > start["version"] and status["pid"] != start["pid"]):
                return
            if status["version"] >= start["version"]+24+n:
                q = measure(start,n)
                if q is not None:
                    record(name,q)
                    break
            time.sleep(25)


if __name__ == "__main__":
    main()

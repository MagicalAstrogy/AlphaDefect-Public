"""Audit every scheduled A10 whole run and the exact frozen policy."""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))

from sts2rl.downfall import (RUN_EXAM_ROUNDS, RUN_EXAM_SIZE, RUN_EXAM_WINS, RUN_KIND,
                            file_sha256, native_run_result, run_assessment_cases, run_boss_counts)


def read(path):
    return json.loads(path.read_bytes())


def check_record(record, assessment, start):
    expected = run_assessment_cases(assessment)
    bank_sha = file_sha256(assessment)
    if (record["kind"] != RUN_KIND or start["kind"] != RUN_KIND or record["ema"] is not True
            or record["bank_sha256"] != bank_sha or start["assessment_sha256"] != bank_sha
            or record["source_checkpoint_sha256"] != start["sha256"]
            or record["version"] < start["first_policy_version"]):
        raise ValueError("Whole-run assessment lineage differs from the sealed learner generation")
    rounds = record["rounds"]
    if not 1 <= len(rounds) <= RUN_EXAM_ROUNDS:
        raise ValueError("Invalid whole-run round count")
    eligible = []
    for index, round_record in enumerate(rounds):
        games = round_record["games"]
        seeds = expected[index]
        if len(games) != RUN_EXAM_SIZE or [g["seed"] for g in games] != seeds:
            raise ValueError("Whole-run games differ from the sealed schedule")
        for game in games:
            keys = ("observed", "native", "complete", "win", "engine_win", "terminal", "stuck")
            if any(type(game[key]) is not bool for key in keys):
                raise ValueError("Invalid whole-run game status")
            if ((game["terminal"] and game["stuck"])
                    or ((game["terminal"] or game["stuck"]) and not game["observed"])):
                raise ValueError("Inconsistent whole-run terminal result")
            if game["native"]:
                fought = game["fought_bosses"]
                outcomes = game["fought_boss_results"]
                if (not game["observed"] or not native_run_result(game["shadowverse_boss_route"], fought, game["engine_win"])
                        or len(fought) != len(outcomes) or any(w is not None and type(w) is not bool for w in outcomes)
                        or any(w is False for w in outcomes[:-1])
                        or (game["engine_win"] and not all(w is True for w in outcomes))):
                    raise ValueError("Whole-run boss order or outcomes differ from the native route")
            complete = game["terminal"] and game["native"]
            if (game["complete"], game["win"]) != (complete, complete and game["engine_win"]):
                raise ValueError("A reported win lacks a terminal native whole run")
        wins, native, complete = (sum(game[key] for game in games) for key in ("win", "native", "complete"))
        accounted = all(game["complete"] or game["stuck"] for game in games)
        passed = accounted and native == RUN_EXAM_SIZE and wins >= RUN_EXAM_WINS
        totals = tuple(round_record[k] for k in ("wins", "n", "native", "complete", "eligible"))
        if totals != (wins, RUN_EXAM_SIZE, native, complete, passed) or round_record["bosses"] != run_boss_counts(games):
            raise ValueError("Whole-run totals differ from its game records")
        eligible.append(passed)
    if not all(eligible[:-1]) or record["qualified"] is not (len(rounds) == RUN_EXAM_ROUNDS and all(eligible)):
        raise ValueError("Whole-run qualification differs from the three-round rule")
    settings = [r.get("evaluation_settings") for r in rounds if r["eligible"]]
    if any(s is not None for s in settings):
        if any(not isinstance(s, dict) or s != settings[0] or s.get("snapshot") != record["snapshot_sha256"]
               or s.get("bank") != bank_sha for s in settings):
            raise ValueError("Qualifying whole-run rounds used different evaluation inputs")
    return rounds


def verify(run_dir, assessment):
    start = read(run_dir / "downfall_run_start.json")
    master = read(run_dir / "downfall_run_mastered.json")
    version = master["version"]
    record = read(run_dir / "downfall_run_assessment" / f"v{version}.json")
    rounds = check_record(record, assessment, start)
    marker = {key: value for key, value in record.items() if key != "rounds"}
    if record["qualified"] is not True or master != marker | {"round_wins": [r["wins"] for r in rounds]}:
        raise ValueError("Whole-run mastery marker differs from the passing record")
    digest = file_sha256(run_dir / "downfall_run_mastered.pt")
    if digest != record["snapshot_sha256"]:
        raise ValueError("Whole-run mastery weights differ from the evaluated snapshot")
    return dict(version=version, sha256=digest, bank_sha256=record["bank_sha256"],
                rounds=[{k: r[k] for k in ("wins", "n", "native", "complete", "bosses")} for r in rounds])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("assessment", type=Path)
    args = parser.parse_args()
    print(json.dumps(verify(args.run_dir, args.assessment), indent=2))

"""Audit the frozen policy and every game against the sealed Downfall assessment."""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))

from sts2rl.downfall import FOCUS_KIND, assessment_cases, file_sha256


def read(path):
    return json.loads(path.read_bytes())


def check_record(record, assessment, training):
    expected = assessment_cases(assessment, training)
    if record["bank_sha256"] != file_sha256(assessment) or record["ema"] is not True:
        raise ValueError("The assessment bank or policy type differs")
    rounds = record["rounds"]
    if not 1 <= len(rounds) <= len(expected):
        raise ValueError("Invalid Downfall round count")
    eligible = []
    for index, round_record in enumerate(rounds):
        cases = expected[index]
        games = round_record["games"]
        if len(cases) != len(games) or len(games) != 220:
            raise ValueError("The recorded games differ from the sealed round size")
        singles, chains = {}, {}
        for case, game in zip(cases, games, strict=True):
            for key in ("seed", "act", "encounter", "next_encounter"):
                if case.get(key) != game[key]:
                    raise ValueError(f"A recorded {key} differs from the sealed case")
            win, complete, stuck, stage2 = (game[key] for key in ("win", "complete", "stuck", "stage2"))
            if any(type(value) is not bool for value in (win, complete, stuck, stage2)):
                raise ValueError("Invalid Downfall game status")
            chain = game["next_encounter"] is not None
            if (complete and stuck) or (win and (not complete or (chain and not stage2))):
                raise ValueError("A recorded win lacks a complete native result")
            counts = chains if chain else singles
            row = counts.setdefault(game["encounter"], [0, 0, 0])
            row[0] += win
            row[1] += 1
            row[2] += complete
        wins, count, complete = (sum(row[k] for row in singles.values()) for k in range(3))
        passed = count == complete == 200 and wins >= 140
        totals = tuple(round_record[k] for k in ("wins", "n", "complete", "eligible"))
        if (round_record["singles"], round_record["chains"]) != (singles, chains) or totals != (wins, count, complete, passed):
            raise ValueError("The round totals differ from its game records")
        eligible.append(passed)
    if not all(eligible[:-1]) or record["qualified"] != (len(rounds) == 3 and all(eligible)):
        raise ValueError("The assessment result differs from the three-round rule")
    return rounds


def verify(run_dir, assessment, training):
    start = read(run_dir / "downfall_start.json")
    master = read(run_dir / "downfall_mastered.json")
    version = master["version"]
    if (start["kind"] != FOCUS_KIND or start["training_bank_sha256"] != file_sha256(training)
            or version < start["first_policy_version"] or master["qualified"] is not True):
        raise ValueError("Downfall mastery lacks a matching training lineage")
    record = read(run_dir / "downfall_assessment" / f"v{version}.json")
    rounds = check_record(record, assessment, training)
    marker = {key: value for key, value in record.items() if key != "rounds"}
    if master != marker | {"round_wins": [r["wins"] for r in rounds]}:
        raise ValueError("Downfall mastery marker differs from the assessment record")
    digest = file_sha256(run_dir / "downfall_mastered.pt")
    if record["snapshot_sha256"] != digest:
        raise ValueError("Downfall mastery weights differ from the evaluated snapshot")
    return dict(version=version, sha256=digest, bank_sha256=record["bank_sha256"],
                rounds=[{k: r[k] for k in ("wins", "n", "complete", "singles", "chains")} for r in rounds])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("assessment", type=Path)
    parser.add_argument("training", type=Path)
    args = parser.parse_args()
    print(json.dumps(verify(args.run_dir, args.assessment, args.training), indent=2))

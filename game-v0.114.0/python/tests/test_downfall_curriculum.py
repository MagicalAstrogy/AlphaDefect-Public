import json
from concurrent.futures import Future
from queue import Queue
from types import SimpleNamespace

import numpy as np
import pytest

from sts2rl import downfall, evaluator
from sts2rl.evaluator import _downfall_round


def test_downfall_sampler_covers_twenty_singles_and_uses_act_roots(monkeypatch):
    roots = tuple((dict(act=act, player_snapshot=f"real-root-{act}"),) for act in range(3))
    monkeypatch.setattr(downfall, "training_roots", lambda _: roots)
    practice = downfall.DownfallPractice("unused", np.random.default_rng(19), 500, 0)
    specs = [practice.sample() for _ in range(20)]

    assert {s["encounter"] for s in specs} == set(downfall.ACT_OF)
    assert len({s["seed"] for s in specs}) == len(specs)
    for spec in specs:
        act = downfall.ACT_OF[spec["encounter"]]
        assert spec["ascension"] == 10
        assert spec["player_snapshot"] == roots[act][0]["player_snapshot"]
        assert "next_encounter" not in spec


def test_downfall_round_counts_missing_games_and_separates_chains():
    singles = [dict(act=act, encounter=boss, seed=f"{act}-{i}-{j}")
               for act, bosses in enumerate(downfall.BOSSES_BY_ACT)
               for i, boss in enumerate(bosses) for j in range(10)]
    a, b = downfall.BOSSES_BY_ACT[2][0], downfall.BOSSES_BY_ACT[2][2]
    specs = singles + [dict(act=2, encounter=a, next_encounter=b, seed=f"chain-{j}") for j in range(2)]
    games = [dict(tag=i, finished=True, downfall_native=True, win=i < 140) for i in range(200)]
    games += [dict(tag=200, finished=True, downfall_native=True, win=True, stage2=False),
              dict(tag=201, finished=True, downfall_native=True, win=True, stage2=True)]

    row = _downfall_round(specs, games)
    assert row["wins"] == 140 and row["n"] == 200 and row["eligible"]
    assert row["chains"][a] == [1, 2, 2]
    row = _downfall_round(specs, [game for game in games if game["tag"] != 146])
    assert row["wins"] == 140 and row["n"] == 200 and row["complete"] == 199
    assert not row["eligible"]
    assert row["games"][146]["seed"] == specs[146]["seed"] and not row["games"][146]["complete"]
    with pytest.raises(ValueError, match="duplicate"):
        _downfall_round(specs, games + [games[0]])


def test_native_whole_run_route_excludes_all_previously_selected_professions():
    act1, act2, act3 = downfall.BOSSES_BY_ACT
    route = [[act1[0]], [act2[1]], [act3[4], act3[6]]]
    assert downfall.native_run_result(route, [route[0][0], route[1][0]], win=False)
    assert downfall.native_run_result(route, [boss for act in route for boss in act], win=True)

    for invalid_route in (
        [route[0], [act2[0]], route[2]],
        [route[0], route[1], [act3[0], act3[6]]],
        [route[0], route[1], [act3[4], act3[2]]],
        [route[0], route[1], [act3[4], act3[5]]],
    ):
        assert not downfall.native_run_result(invalid_route, [], win=False)


def test_whole_run_requires_an_outcome_for_every_scheduled_seed():
    size, wins = downfall.RUN_EXAM_SIZE, downfall.RUN_EXAM_WINS
    seeds = [f"whole-{i}" for i in range(size)]
    act1, act2, act3 = downfall.BOSSES_BY_ACT
    route = [[act1[0]], [act2[1]], [act3[4], act3[6]]]
    cleared = [dict(scheduled_boss=True, encounter=boss, won=True)
               for act in route for boss in act]
    games = [dict(tag=i, seed=seed, finished=True, downfall_native=True, shadowverse_boss_route=route,
                  win=i < wins, combats=cleared if i < wins else [])
             for i, seed in enumerate(seeds)]
    assert evaluator._downfall_run_round(seeds, games)["eligible"]

    games[-1]["finished"] = False
    partial = evaluator._downfall_run_round(seeds, games)
    assert (partial["wins"], partial["n"], partial["native"], partial["complete"]) == (wins, size, size, size - 1)
    assert not partial["eligible"]

    games[-1]["stuck"] = True
    failed = evaluator._downfall_run_round(seeds, games)
    assert (failed["wins"], failed["n"], failed["complete"]) == (wins, size, size - 1)
    assert failed["eligible"] and failed["games"][-1]["stuck"] and not failed["games"][-1]["win"]


def _pending_whole_run(tmp_path):
    rounds = [[f"{downfall.RUN_EXAM_SEED_PREFIX}{r}-{g}" for g in range(downfall.RUN_EXAM_SIZE)]
              for r in range(downfall.RUN_EXAM_ROUNDS)]
    bank = tmp_path / "bank.json"
    bank.write_text(json.dumps({"kind": downfall.RUN_KIND, "rounds": rounds}))
    snapshot = tmp_path / ".downfall_run_eval_snapshot.pt"
    snapshot.write_bytes(b"test policy")
    pending_path = tmp_path / ".downfall_run_eval_pending.json"
    pending = dict(kind=downfall.RUN_KIND, version=12, ema=True, source_checkpoint_sha256="checkpoint",
                   bank_sha256=downfall.file_sha256(bank), snapshot_sha256=downfall.file_sha256(snapshot),
                   rounds=[])
    cfg = SimpleNamespace(downfall_full_run=True, downfall_run_assessment_bank=str(bank),
                          manual_gold_start=None, route_summary=True, eval_envs=1, eval_workers=1,
                          cut_flags=lambda evaluating: {})
    return rounds, snapshot, pending_path, pending, cfg


def test_whole_run_assessment_restarts_next_distinct_round_with_same_snapshot(tmp_path):
    rounds, snapshot, journal, pending, cfg = _pending_whole_run(tmp_path)
    journal.write_text(json.dumps(pending))
    task_queue = Queue()
    rounds_played = []
    act1, act2, act3 = downfall.BOSSES_BY_ACT
    route = [[act1[0]], [act2[1]], [act3[4], act3[6]]]
    encounters = [boss for act in route for boss in act]

    def submit(fail_after_second_round, _, snapshot_path, version, envs):
        assert version == 12 and downfall.file_sha256(snapshot_path) == pending["snapshot_sha256"]
        if len(rounds_played) == 2 and fail_after_second_round:
            raise RuntimeError("simulated evaluator interruption")
        tasks = [task_queue.get_nowait()[0] for _ in range(downfall.RUN_EXAM_SIZE)]
        rounds_played.append([req["seed"] for req in tasks])
        assert all(req["ascension"] == 10 and req["downfall_run"] for req in tasks)
        games = []
        for req in tasks:
            win = req["tag"] < downfall.RUN_EXAM_WINS
            games.append(dict(tag=req["tag"], seed=req["seed"], finished=True, downfall_native=True,
                              shadowverse_boss_route=route, win=win,
                              combats=[dict(scheduled_boss=True, encounter=boss, won=True)
                                       for boss in encounters] if win else []))
        result = Future()
        result.set_result(games)
        return result

    def loop(fail):
        pool = SimpleNamespace(submit=lambda *args: submit(fail, *args))
        evaluator._downfall_eval_loop(cfg, None, tmp_path, SimpleNamespace(is_set=lambda: False), None,
                                      str(snapshot), pool, task_queue, {"run": SimpleNamespace(value=0)})

    with pytest.raises(RuntimeError, match="interruption"):
        loop(True)
    saved = json.loads(journal.read_text())
    assert rounds_played == rounds[:2]
    assert [r["wins"] for r in saved["rounds"]] == [28, 28]
    assert not (tmp_path / "downfall_run_mastered.json").exists()
    # A process restart has a fresh task queue. The old third round was not committed.
    task_queue = Queue()
    loop(False)
    assert rounds_played == rounds
    assert not journal.exists()
    master = json.loads((tmp_path / "downfall_run_mastered.json").read_text())
    assert master["round_wins"] == [28, 28, 28]
    assert downfall.file_sha256(tmp_path / "downfall_run_mastered.pt") == pending["snapshot_sha256"]


@pytest.mark.parametrize("qualified", [False, True])
def test_committed_whole_run_assessment_is_not_replayed_or_overwritten(tmp_path, qualified):
    _, snapshot, journal, pending, cfg = _pending_whole_run(tmp_path)
    journal.write_text(json.dumps(pending))
    rounds = [{"eligible": True, "wins": 28}] * 3 if qualified else [{"eligible": False, "wins": 9}]
    results = tmp_path / "downfall_run_assessment"
    results.mkdir()
    scored = results / "v12.json"
    scored.write_text(json.dumps(dict(pending, qualified=qualified, rounds=rounds)))
    stamp = scored.stat()
    alive = SimpleNamespace(is_set=lambda: not journal.exists())
    evaluator._downfall_eval_loop(cfg, None, tmp_path, alive, None, str(snapshot), None, None, None)
    assert not journal.exists()
    assert (scored.stat().st_ino, scored.stat().st_mtime_ns) == (stamp.st_ino, stamp.st_mtime_ns)
    master = tmp_path / "downfall_run_mastered.pt"
    assert master.exists() is qualified
    if qualified:
        assert downfall.file_sha256(master) == pending["snapshot_sha256"]

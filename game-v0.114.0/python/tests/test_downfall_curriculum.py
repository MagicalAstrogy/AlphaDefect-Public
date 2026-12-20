import json
from pathlib import Path
from concurrent.futures import Future
from queue import Queue
from types import SimpleNamespace

import numpy as np
import pytest

from sts2rl import downfall, evaluator
from sts2rl.evaluator import _downfall_round


def test_downfall_sampler_covers_all_singles_and_uses_act_roots(monkeypatch):
    roots = tuple((dict(act=act, player_snapshot=f"real-root-{act}"),) for act in range(3))
    monkeypatch.setattr(downfall, "training_roots", lambda _: roots)
    practice = downfall.DownfallPractice("unused", np.random.default_rng(19), 500, 0)
    specs = [practice.sample() for _ in downfall.ACT_OF]

    assert {s["encounter"] for s in specs} == set(downfall.ACT_OF)
    assert len({s["seed"] for s in specs}) == len(specs)
    for spec in specs:
        act = downfall.ACT_OF[spec["encounter"]]
        assert spec["ascension"] == 10
        assert spec["player_snapshot"] == roots[act][0]["player_snapshot"]
        assert "next_encounter" not in spec


def test_mixed_practice_replays_matching_run_entries_and_falls_back_to_bank(monkeypatch):
    roots = tuple((dict(act=act, player_snapshot="bank"),) for act in range(3))
    monkeypatch.setattr(downfall, "training_roots", lambda _: roots)
    encounter, other = downfall.BOSSES_BY_ACT[2][:2]
    pools = [[], [], [dict(act=2, encounter=encounter, snap="first-entry"),
                      dict(act=2, encounter=encounter, snap="second-entry", second=True)]]
    practice = downfall.DownfallPractice("unused", np.random.default_rng(19), 0, 0)
    practice.singles = [other, encounter]
    assert practice.sample(pools)["player_snapshot"] == "first-entry"
    assert practice.sample(pools)["player_snapshot"] == "bank"


def test_practice_arms_change_only_one_fraction():
    from sts2rl.config import TrainConfig

    folder = Path(__file__).resolve().parents[2] / "tools/colab"
    def load(arm):
        name = "forestcraft_downfall" + (f"_{arm}" if arm else "") + "_config.json"
        return TrainConfig.from_args(["--config", str(folder / name)])
    production, e1, e2 = [load(arm) for arm in ("", "e1", "e2")]
    # E1 and E2 remain the original paired experiment. The live recipe now
    # also draws real second fights from the Act 3 single-fight budget.
    defaults = TrainConfig()
    assert defaults.downfall_chain_fraction == e2.downfall_chain_fraction == .10
    assert defaults.downfall_second_fraction == e1.downfall_second_fraction == 0
    assert production.run_fraction == e1.run_fraction == e2.run_fraction == .7
    assert production.downfall_chain_fraction == e1.downfall_chain_fraction == .25
    assert production.downfall_second_fraction == .12
    assert production.downfall_failure_mix == .5
    assert production.macro_choice_trace and production.downfall_split_combat_adv
    assert e2.to_dict() == dict(e1.to_dict(), downfall_chain_fraction=.10, downfall_second_fraction=.15)


@pytest.mark.parametrize("chain,second", [(-.1, 0), (1, 0), (.1, -.1), (.1, .46), (.25, float("nan"))])
def test_invalid_practice_budget(chain, second):
    with pytest.raises(ValueError):
        downfall.validate_practice_fractions(chain, second)


def test_second_only_uses_true_entry_and_preserves_act_one_two_quota(monkeypatch):
    from collections import Counter
    roots = tuple((dict(act=act, player_snapshot="bank"),) for act in range(3))
    monkeypatch.setattr(downfall, "training_roots", lambda _: roots)
    first, same_profession, other = downfall.BOSSES_BY_ACT[2][:3]
    real = dict(act=2, second=True, prev=first, encounter=other, snap="post-first-snapshot")
    pool = [real, dict(real, prev=same_profession, encounter=first), dict(real, second=False),
            dict(real, prev=None), dict(real, act=1)]
    practice = downfall.DownfallPractice("unused", np.random.default_rng(17031), 0, .1, .15)
    counts = Counter()
    for _ in range(20000):
        spec = practice.sample(second_pool=pool)
        kind = downfall.practice_kind(spec["act"], spec.get("next_encounter"), spec.get("second"))
        counts[kind] += 1
        if kind == "chain":
            assert downfall.profession(spec["encounter"]) != downfall.profession(spec["next_encounter"])
        if kind == "second_only":
            assert (spec["prev_encounter"], spec["encounter"], spec["player_snapshot"]) == (first, other, real["snap"])
            assert "next_encounter" not in spec
    expected = dict(chain=.1, act1_single=.225, act2_single=.225, act3_single=.30, second_only=.15)
    assert set(counts) == set(expected)
    for kind, fraction in expected.items():
        assert counts[kind] / 20000 == pytest.approx(fraction, abs=.009)


def test_missing_second_entry_falls_back_to_the_same_act_three_single(monkeypatch):
    roots = tuple((dict(act=act, player_snapshot=f"bank-{act}"),) for act in range(3))
    monkeypatch.setattr(downfall, "training_roots", lambda _: roots)
    practice = downfall.DownfallPractice("unused", np.random.default_rng(3), 0, 0, .5)
    practice.singles = [downfall.BOSSES_BY_ACT[2][1]]
    spec = practice.sample()
    assert spec["second_fallback"] and not spec.get("second")
    assert spec["act"] == 2 and spec["player_snapshot"] == "bank-2"
    assert "prev_encounter" not in spec and "next_encounter" not in spec


def test_second_only_native_header():
    prev, _, cur = downfall.BOSSES_BY_ACT[2][:3]
    spec = dict(act=2, encounter=cur, second=True, prev_encounter=prev)
    obs = SimpleNamespace(act=2, header=np.zeros(26, dtype=int))
    vocab = ["", "ENCOUNTER." + prev, "ENCOUNTER." + cur]
    obs.header[16:18] = [1, 2]
    obs.header[23:26] = [0, 1, 1]
    assert downfall.native_boss_matches(obs, spec, vocab)
    obs.header[16:18] = [2, 0]
    assert not downfall.native_boss_matches(obs, spec, vocab)


def test_lethal_opening_preserves_native_boss_identity():
    from sts2env import Sts2Env

    boss, _, other = downfall.BOSSES_BY_ACT[2][:3]
    base = dict(character=downfall.FORESTCRAFT_ID, ascension=10, act=2,
                seed="DWF-RESET-REGRESSION", encounter=boss, shadowverse_bosses=True,
                hp=1, max_hp=100, relics=["ROYAL_POISON"])
    with Sts2Env() as env:
        vocab = env.vocab()
        for fields in ({}, {"next_encounter": other}, {"second": True, "prev_encounter": other}):
            spec = dict(base, **fields)
            obs = env.reset_combat(spec)
            assert obs.done and not obs.victory and obs.hp == obs.steps == 0
            assert not obs.in_combat and downfall.native_boss_matches(obs, spec, vocab)
            assert not downfall.native_boss_matches(obs, dict(spec, encounter=other), vocab)


def test_downfall_round_counts_missing_games_and_separates_chains():
    singles = [dict(act=act, encounter=boss, seed=f"{act}-{i}-{j}")
               for act, bosses in enumerate(downfall.BOSSES_BY_ACT)
               for i, boss in enumerate(bosses) for j in range(10)]
    a, b = downfall.BOSSES_BY_ACT[2][0], downfall.BOSSES_BY_ACT[2][2]
    specs = singles + [dict(act=2, encounter=a, next_encounter=b, seed=f"chain-{j}") for j in range(2)]
    count = len(singles)
    wins = count * 7 // 10
    games = [dict(tag=i, finished=True, downfall_native=True, win=i < wins) for i in range(count)]
    games += [dict(tag=count, finished=True, downfall_native=True, win=True, stage2=False),
              dict(tag=count + 1, finished=True, downfall_native=True, win=True, stage2=True)]

    row = _downfall_round(specs, games)
    assert row["wins"] == wins and row["n"] == count and row["eligible"]
    assert row["chains"][a] == [1, 2, 2]
    row = _downfall_round(specs, [game for game in games if game["tag"] != wins])
    assert row["wins"] == wins and row["n"] == count and row["complete"] == count - 1
    assert not row["eligible"]
    assert row["games"][wins]["seed"] == specs[wins]["seed"] and not row["games"][wins]["complete"]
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


@pytest.mark.parametrize("new_native,rerun", [("engine-one", False), ("engine-two", True)])
def test_interrupted_round_keeps_completed_and_stuck_runs(tmp_path, monkeypatch, new_native, rerun):
    rounds, snapshot, journal, pending, cfg = _pending_whole_run(tmp_path)
    journal.write_text(json.dumps(pending))
    cfg.eval_merge_equiv, cfg.eval_device = True, "cpu"
    cfg.max_steps_run, cfg.max_steps_fight, cfg.eval_time_cap = 10000, None, 600
    revision = "engine-one"
    monkeypatch.setattr(evaluator, "_run_evaluation_revision", lambda: revision)
    route = [[downfall.BOSSES_BY_ACT[0][0]], [downfall.BOSSES_BY_ACT[1][1]], list(downfall.BOSSES_BY_ACT[2][4:7:2])]
    def make_game(tag):
        return dict(tag=tag, seed=rounds[0][tag], finished=tag != 2, win=False, stuck=tag == 2,
                    downfall_native=True, shadowverse_boss_route=route, combats=[])

    def loop(interrupt):
        events, jobs = Queue(), Queue()
        def simulate(_, path, version, envs, round_id):
            assert round_id == (version, pending["snapshot_sha256"], 0)
            scheduled = []
            while not jobs.empty():
                scheduled.append(jobs.get_nowait()[0]["tag"])
            expected = list(range(40)) if interrupt or rerun else list(range(3, 40))
            assert scheduled == expected
            rows = [make_game(i) for i in scheduled]
            for game in rows[:3] if interrupt else rows:
                events.put((round_id, evaluator._run_receipt(game)))
            future = Future()
            if interrupt:
                future.set_exception(RuntimeError("worker interrupted"))
            else:
                future.set_result(rows)
            return future
        evaluator._downfall_eval_loop(cfg, None, tmp_path, SimpleNamespace(is_set=lambda: not journal.is_file()),
                                      None, str(snapshot), SimpleNamespace(submit=simulate), jobs,
                                      {"run": SimpleNamespace(value=0)}, run_results=events)

    with pytest.raises(RuntimeError, match="worker interrupted"):
        loop(True)
    partial = json.loads(journal.read_text())
    assert [row["tag"] for row in partial["partial_round"]["games"]] == [0, 1, 2]
    assert not partial["rounds"]
    revision = new_native
    loop(False)
    final = json.loads((tmp_path / "downfall_run_assessment/v12.json").read_text())
    assert "partial_round" not in final
    assert final["rounds"] == [evaluator._downfall_run_round(rounds[0], [make_game(i) for i in range(40)])]
    if not rerun:
        # Recovery may combine an earlier backup of the active journal and the later scored round.
        journal.write_text(json.dumps(partial))
        loop(False)
        partial["partial_round"]["games"][0]["stuck"] = True
        journal.write_text(json.dumps(partial))
        with pytest.raises(ValueError, match="differs from a saved game"):
            loop(False)


@pytest.mark.parametrize("resume_revision,first_round", [("same engine", 1), ("changed engine", 0)])
def test_pending_qualifying_rounds_bind_effective_policy(tmp_path, monkeypatch, resume_revision, first_round):
    rounds, snapshot, journal, pending, cfg = _pending_whole_run(tmp_path)
    journal.write_text(json.dumps(pending))
    cfg.eval_merge_equiv, cfg.eval_device = True, "cpu"
    cfg.max_steps_run, cfg.max_steps_fight, cfg.eval_time_cap = 10000, 800, 600
    revision = "same engine"
    monkeypatch.setattr(evaluator, "_run_evaluation_revision", lambda: revision)
    a, b, c = downfall.BOSSES_BY_ACT
    route = [[a[0]], [b[1]], [c[4], c[6]]]
    cleared = [dict(scheduled_boss=True, encounter=name, won=True) for act in route for name in act]

    def assess(interrupt):
        cases, events = Queue(), Queue()
        visits = []
        def submit(_, path, version, envs, round_id):
            k = round_id[-1]
            visits.append(k)
            requests = [cases.get_nowait()[0] for _ in range(40)]
            assert [r["seed"] for r in requests] == rounds[k]
            future = Future()
            if interrupt and k == 1:
                future.set_exception(RuntimeError("interrupted second round"))
            else:
                future.set_result([dict(tag=r["tag"], seed=r["seed"], finished=True, downfall_native=True,
                                        win=True, stuck=False, shadowverse_boss_route=route, combats=cleared)
                                   for r in requests])
            return future
        def run():
            evaluator._downfall_eval_loop(cfg, None, tmp_path, SimpleNamespace(is_set=lambda: not journal.is_file()),
                                          None, str(snapshot), SimpleNamespace(submit=submit), cases,
                                          {"run": SimpleNamespace(value=0)}, run_results=events)
        if interrupt:
            with pytest.raises(RuntimeError, match="interrupted second round"):
                run()
        else:
            run()
        return visits

    assert assess(True) == [0, 1]
    revision = resume_revision
    assert assess(False) == list(range(first_round, 3))
    result = json.loads((tmp_path / "downfall_run_assessment/v12.json").read_text())
    assert result["qualified"] and all(r["evaluation_settings"]["native"] == revision for r in result["rounds"])

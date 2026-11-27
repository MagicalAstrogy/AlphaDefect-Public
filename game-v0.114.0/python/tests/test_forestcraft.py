"""Run against the built v0.114.0 engine with PYTHONPATH=python."""
import itertools
import json
import threading
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from sts2env import Sts2Env
from sts2env.protocol import ActionKind as A, DecisionKind, TokenKind, Zone
from sts2rl.archetypes import (FORESTCRAFT_ALL_10 as ALL, FORESTCRAFT_ID, FORESTCRAFT_INITIAL_4 as FOCUS,
                               ensure_archetype_state, load_archetype_state, matching_snapshots, maybe_rotate_archetypes,
                               sample_eval_archetypes, sample_train_archetypes)
from sts2rl.catalog import Catalog
from sts2rl.config import TrainConfig
from sts2rl.curriculum import CombatCurriculum, CurriculumConfig, SnapshotPools
from sts2rl.evaluator import _eval_journal, _finish_round, _weight_hash
from sts2rl.features import Ragged, collate_ragged
from sts2rl.greedy import equivalence_classes
from sts2rl.solver_pool import SolverPool


@pytest.fixture(scope="module")
def engine(tmp_path_factory):
    with (tmp_path_factory.mktemp("engine") / "stderr.log").open("w") as log, Sts2Env(labels=True, log=log) as env:
        yield env


def fixture_spec(cards=(), seed="CHECK1", **extra):
    deck = [dict(id="SHADOWVERSEBYDMOD_CARD_" + c) if isinstance(c, str) else c for c in cards]
    return dict(character=FORESTCRAFT_ID, seed=seed, ascension=0, act=0, encounter="weak",
                archetypes=FOCUS, deck=deck) | extra


def indices(obs, kind, label=""):
    return [i for i, text in enumerate(obs.labels) if obs.cand_ints[i, 0] == kind and label in text]


def choose(engine, obs, kind, label=""):
    options = indices(obs, kind, label)
    assert options, (kind, label, obs.labels)
    return engine.step(options[0])


def hand_size(o):
    return np.count_nonzero((o.tok_ints[:, 0] == TokenKind.CARD) & (o.tok_ints[:, 2] == Zone.HAND))


def test_practice_result_uses_native_combat_victory(engine):
    from sts2env.protocol import parse

    path = Path(__file__).parent / "fixtures/forestcraft_terminal.json"
    for case in json.loads(path.read_text()):
        engine._proc.send(case["reset"])
        obs = parse(engine._proc.recv())
        won_before = obs.header[12]
        for action in case["actions"]:
            assert not obs.done and not obs.stuck and 0 <= action < obs.num_actions
            obs = engine.step(action)
        if case["case"] == "moelle_after_victory":
            assert obs.header[12] == won_before + 1 and not obs.in_combat
            assert obs.done and obs.victory and not obs.stuck
        else:
            assert obs.header[12] == won_before and obs.in_combat
            assert obs.stuck and not obs.done and not obs.victory


@pytest.mark.parametrize("case", json.loads((Path(__file__).parent / "fixtures/forestcraft_rewards.json").read_text()),
                         ids=lambda case: case["case"])
def test_full_run_can_collect_rewards_and_continue(engine, case):
    obs = engine.reset_run(FORESTCRAFT_ID, 10, case["seed"], snapshots=True, route_summary=True, privileged=True,
                           loop_cut=True, stall_turns=12, future_content=True, oracle=True, archetypes=FOCUS)
    for action in case["actions"][:-1]:
        assert not obs.done and not obs.stuck and 0 <= action < obs.num_actions
        obs = engine.step(action)
    action = case["actions"][-1]
    if case["case"] == "countdown_victory":
        assert obs.cand_ints[action, 0] == A.END_TURN
        wins = obs.header[12]
        obs = engine.step(action)
        assert obs.header[12] == wins + 1 and obs.decision == DecisionKind.REWARDS
        obs = choose(engine, obs, A.TAKE_REWARD, "卡牌奖励")
    else:
        assert obs.labels[action] == "REROLL"
        previous = obs.labels
        obs = engine.step(action)
        assert obs.labels != previous and "REROLL" not in obs.labels
    assert obs.decision == DecisionKind.CARD_REWARD
    obs = choose(engine, obs, A.PICK_CARD_REWARD)
    assert obs.decision == DecisionKind.REWARDS
    assert choose(engine, obs, A.LEAVE).decision == DecisionKind.MAP


def test_amulet_reservation_and_clone(engine):
    obs = engine.reset_combat(fixture_spec(["DARKHAVEN_GRACE", "FOREST_ATTACK", "FOREST_DEFENSE"]))
    obs = choose(engine, obs, A.PLAY_CARD, "DARKHAVEN")
    assert engine.snapshot(0)["objects"] > 0
    def click(o):
        selected = choose(engine, o, A.CLICK_AMULET)
        after = choose(engine, selected, A.SELECT_CARD)
        assert not indices(after, A.CLICK_AMULET)
        assert len(indices(choose(engine, after, A.END_TURN), A.CLICK_AMULET)) == 1
        return after
    first = click(obs)
    second = click(engine.restore(0))
    np.testing.assert_array_equal(first.tok_feats, second.tok_feats)
    engine.drop(0)


@pytest.mark.parametrize("limit,relics", [(13, []), (15, ["SHADOWVERSEBYDMOD_RELIC_CHARGED_FORESTCRAFT_STARTING_RELIC"])])
def test_draw_preview_and_actual_cap(engine, limit, relics):
    obs = engine.reset_combat(fixture_spec(["FOREST_DEFENSE"] * 35, relics=["BAG_OF_PREPARATION"] * 3 + relics,
                                          potions=["SWIFT_POTION", "SWIFT_POTION"]))
    assert obs.header[0] == 30 and hand_size(obs) >= 10
    for _ in range(2):
        old = hand_size(obs)
        assert obs.header[27] == limit - old
        idx = indices(obs, A.USE_POTION, "SWIFT")[0]
        assert obs.cand_feats[idx, 13] == min(3, limit - old)
        obs = engine.step(idx)
        assert hand_size(obs) == min(old + 3, limit)


def test_fusion_cancel_single_material_and_automatic_fusion(engine):
    obs = engine.reset_combat(fixture_spec(["TERRORFORMER", "FOREST_ATTACK"]))
    choice = choose(engine, obs, A.FUSE_CARD)
    assert len(indices(choice, A.SELECT_CARD)) == 1
    cancelled = choose(engine, choice, A.CONFIRM_SELECTION)
    assert hand_size(cancelled) == 2 and not indices(cancelled, A.FUSE_CARD)
    reopened = choose(engine, choose(engine, cancelled, A.END_TURN), A.FUSE_CARD)
    fused = choose(engine, reopened, A.SELECT_CARD)
    assert hand_size(fused) == 1 and not indices(fused, A.FUSE_CARD)
    obs = engine.reset_combat(fixture_spec(["LEGACY_GEM_LIGHT"] * 2 + ["FOREST_DEFENSE", "FOREST_ATTACK"],
                                          potions=["GAMBLERS_BREW"]))
    after = choose(engine, obs, A.FUSE_CARD, "LEGACY_GEM_LIGHT")
    assert after.decision == DecisionKind.COMBAT and not indices(after, A.FUSE_CARD, "LEGACY_GEM_LIGHT")
    selection = choose(engine, after, A.USE_POTION)
    assert choose(engine, selection, A.CONFIRM_SELECTION).decision == DecisionKind.COMBAT


def test_vessel_seal_exact_power_and_energy(engine):
    engine.reset_combat(fixture_spec(["PURGATION_BLESSING"] + ["FOREST_DEFENSE"] * 10,
                                    relics=["SHADOWVERSEBYDMOD_RELIC_VESSEL_RELIC"]))
    snap = json.loads(engine.player()["snapshot"])
    vessel = next(r for r in snap["relics"] if r["id"].endswith("VESSEL_RELIC"))
    next(p for p in vessel["props"]["ints"] if p["name"] == "PortalcraftCardsAdded")["value"] = 10
    spec = fixture_spec(player_snapshot=json.dumps(snap))
    full = engine.reset_combat(spec)
    idx = indices(full, A.RIGHT_CLICK_POWER, "VESSEL_SEAL")[0]
    actor, target, power = full.cand_ints[idx, 1:4]
    assert full.tok_ints[actor, 0] == TokenKind.CREATURE and target == -1 and power > 1
    used = engine.step(idx)
    assert not indices(used, A.RIGHT_CLICK_POWER, "VESSEL_SEAL")
    assert hand_size(used) == hand_size(full) + 1
    spent = choose(engine, engine.reset_combat(spec), A.PLAY_CARD, "FOREST_DEFENSE")
    assert not indices(spent, A.RIGHT_CLICK_POWER, "VESSEL_SEAL")


def test_minions_and_liam_group_target(engine):
    liam = dict(id="SHADOWVERSEBYDMOD_CARD_LIAM_CRAZED_CREATOR", upgrades=1)
    obs = engine.reset_combat(fixture_spec(["SYNCHRONOUS_HEARTS", liam], relics=["LANTERN"], potions=["ENERGY_POTION"]))
    summoned = choose(engine, obs, A.PLAY_CARD, "SYNCHRONOUS")
    acts = indices(summoned, A.RIGHT_CLICK_POWER, "MINION_ATTACK_ACTION")
    target = summoned.cand_ints[acts[0], 2]
    pair = [i for i in acts if summoned.cand_ints[i, 2] == target]
    assert len(pair) == 2 and len(set(summoned.cand_ints[pair, 1])) == 2
    assert all(summoned.tok_ints[p, 0] == TokenKind.CREATURE for p in summoned.cand_ints[pair, 1])
    assert np.all(summoned.cand_ints[pair, 3] > 1)
    batch = collate_ragged(Ragged.from_obs([summoned]))
    np.testing.assert_array_equal(batch.cand_a[pair], summoned.cand_ints[pair, 1])
    np.testing.assert_array_equal(batch.cand_b[pair], target)
    classes = equivalence_classes(summoned)
    assert classes[pair[0]] != classes[pair[1]]
    # Same contents and instance features still cannot merge two distinct actors.
    a, b = summoned.cand_ints[pair, 1]
    summoned.tok_ints = summoned.tok_ints.copy()
    summoned.tok_feats = summoned.tok_feats.copy()
    summoned.cand_feats = summoned.cand_feats.copy()
    summoned.tok_ints[b] = summoned.tok_ints[a]
    summoned.tok_feats[b] = summoned.tok_feats[a]
    summoned.cand_feats[pair[1]] = summoned.cand_feats[pair[0]]
    assert equivalence_classes(summoned)[pair[0]] != equivalence_classes(summoned)[pair[1]]
    charged = choose(engine, summoned, A.USE_POTION)
    puppets = choose(engine, charged, A.PLAY_CARD, "LIAM")
    choices = indices(puppets, A.PLAY_CARD, "ENHANCED_PUPPET")
    assert len(choices) == len(set(puppets.cand_ints[choices, 1])) == 3
    assert np.all(puppets.cand_ints[choices, 2] == -1)
    assert len(indices(engine.step(choices[0]), A.PLAY_CARD, "ENHANCED_PUPPET")) == 2


def test_all_210_pools_match_real_game(engine):
    catalog = Catalog()
    cur = CombatCurriculum(catalog, CurriculumConfig.for_character("FORESTCRAFT"))
    assert set(cur.potions) == set(catalog.potion_pool(["IRONCLAD_POTION_POOL", "SHARED_POTION_POOL"], ("Common", "Uncommon", "Rare")))
    for i, active in enumerate(itertools.combinations(ALL, 4)):
        seed = f"POOL-{i}"
        engine.reset_combat(fixture_spec(["FOREST_DEFENSE"], seed=seed, archetypes=list(active)))
        data = json.loads(engine.player()["snapshot"])["archetype_run_data"]
        py_pool = set(itertools.chain.from_iterable(cur.cards_for(active, seed=seed).values()))
        assert set(data["ResolvedActiveArchetypeIds"]) == set(active)
        assert data["FullCardPoolEnabled"] and data["NostalgicCardsEnabled"]
        assert py_pool == set(data["ResolvedAvailableCardIds"]), (active, seed)
        assert not any(catalog.entities["CARD." + cid]["multiplayer_constraint"] == "MultiplayerOnly" for cid in py_pool)
    for sample in [cur.sample(1, **kwargs) for kwargs in ({}, {"boss_fraction": 1}, {"mix_fraction": 1})]:
        pool = cur.cards_for(sample["archetypes"], seed=sample["seed"])
        ids = set(itertools.chain.from_iterable(pool.values()))
        assert all(card["id"] in ids or catalog.entities["CARD." + card["id"]]["rarity"] in {"Basic", "Curse"}
                   for card in sample["deck"])


def test_snapshot_replays_preserve_pool(engine, tmp_path):
    active = ["natura", "machina", "wood", "beast"]
    engine.reset_combat(fixture_spec(["FOREST_DEFENSE"], archetypes=active))
    snapshot = engine.player()["snapshot"]
    data = json.loads(snapshot)["archetype_run_data"]
    assert data["ResolvedRandomPoolCardIds"] and data["ResolvedPoolChecksum"]
    cfg = TrainConfig.for_character("FORESTCRAFT")
    cfg.run_dir = str(tmp_path)
    cfg.solver_export_every_s = [1, 1, 1]
    solver = SolverPool(cfg, 0)
    solver.maybe_export({"act": 0, "room": "Boss", "encounter": "weak"}, snapshot)
    entry = json.loads(next(solver.pending.glob("*.json")).read_text())
    assert entry["spec"]["archetypes"] == active
    engine.reset_combat(entry["spec"] | {"archetypes": FOCUS, "seed": "REPLAY"})
    assert json.loads(engine.player()["snapshot"])["archetype_run_data"] == data
    engine.reset_run(FORESTCRAFT_ID, 0, "ACT-REPLAY", archetypes=FOCUS,
                     act_start={"Act": 1, "Player": snapshot, "History": "[]", "Events": "[]"})
    assert json.loads(engine.player()["snapshot"])["archetype_run_data"] == data


def test_config_and_sampling(tmp_path):
    cfg = TrainConfig.from_args(["--character", "FORESTCRAFT"])
    assert cfg.run_dir == "runs/forestcraft" and cfg.rolling_archetypes
    assert cfg.model.n_zones == 19 and cfg.model.vocab_size == 8192
    assert cfg.full_card_pool and cfg.nostalgic_cards
    cfg.run_fraction = .01
    assert [cfg.run_env_count(i) for i in (0, 1, 2)] == [0, 1, 1]
    cfg.run_fraction = 0
    assert cfg.run_env_count(1) == 0
    st = ensure_archetype_state(tmp_path, cfg)
    assert st["focus"] == FOCUS
    cfg.archetype_rotate_winrate = .75
    assert ensure_archetype_state(tmp_path, cfg)["rotate_winrate"] == .75
    with pytest.raises(ValueError, match="FORES"):
        ensure_archetype_state(tmp_path, TrainConfig.for_character("DEFECT"))
    st.update(focus=ALL[1:5], retired=ALL[:1])
    rng = np.random.default_rng(31)
    samples = [sample_train_archetypes(st, rng) for _ in range(4000)]
    review = [a for a, k in samples if k == "review"]
    assert 700 < len(review) < 900
    assert all(len(set(a)) == 4 and ALL[0] in a for a in review)


def test_rotation_does_not_replace_scheduled_combinations_with_old_snapshots(engine):
    engine.reset_combat(fixture_spec(["FOREST_DEFENSE"]))
    saved = engine.player()["snapshot"]
    pool = SnapshotPools(8)
    for act in range(3):
        pool.add(dict(act=act, room="Boss", encounter="boss"), saved)
    focus = ALL[1:5]
    state = dict(phase="frontier", focus=focus, retired=ALL[:1], all_archetypes=ALL, review_prob=.2)
    cur = CombatCurriculum(Catalog(), CurriculumConfig.for_character(FORESTCRAFT_ID), seed=491)
    cur.set_archetypes(focus)
    schedule_rng = np.random.default_rng(932)
    scheduled = [sample_train_archetypes(state, schedule_rng)[0] for _ in range(1000)]
    assert 750 < sum(a == focus for a in scheduled) < 850
    for selected in itertools.chain(scheduled, itertools.combinations(ALL, 4)):
        spec = cur.sample(.5, boss_fraction=1, pools=pool, real_share=1, archetypes=selected)
        assert set(spec["archetypes"]) == set(selected)
        if set(selected) == set(FOCUS):
            assert spec["player_snapshot"] == saved
        else:
            assert "player_snapshot" not in spec and spec["deck"]
    assert all(len(bosses) == 1 and bosses[0]["snap"] == saved for bosses in pool.boss)


def test_specialist_replays_select_and_restore_the_matching_snapshot(engine, tmp_path):
    cur = CombatCurriculum(Catalog(), CurriculumConfig.for_character(FORESTCRAFT_ID), seed=24)
    cur.boss_act_probs = (0, 0, 1)
    pool = SnapshotPools(16)
    focus = ALL[1:5]
    starts, problems = [], []
    cfg = TrainConfig.for_character("FORESTCRAFT")
    cfg.run_dir = str(tmp_path)
    solver = SolverPool(cfg, 0)
    for i, active in enumerate((FOCUS, focus)):
        engine.reset_combat(fixture_spec(["FOREST_DEFENSE"], archetypes=active))
        snap = engine.player()["snapshot"]
        for room in ("Monster", "Elite", "Boss"):
            # The earlier label can disagree with the selection inside an imported snapshot.
            pool.add(dict(act=2, room=room, encounter="boss"), snap, archetypes=FOCUS,
                     second=(room == "Boss"), next_encounter="SECOND")
        pool.add_probe(2, snap, None)
        starts.append(dict(Act=2, Player=snap, History="[]", Events="[]", _archetypes=active))
        problems.append(dict(encounter="boss", next="SECOND", snap=snap, archetypes=active, id=str(i)))
        with solver.labeled.open("a") as f:
            f.write(json.dumps(dict(id=str(i), act=2, win=True,
                                    spec=dict(player_snapshot=snap, archetypes=FOCUS))) + "\n")
    solver.refresh()
    selected = list(reversed(focus))
    for opts, field in [({"second_share": 1}, "second"), ({"probe_share": 1}, "probe"),
                        ({"chain_share": 1}, "next_encounter"), ({"solver": solver, "solver_share": 1}, "cert")]:
        spec = cur.sample(.5, boss_fraction=1, pools=pool, real_share=1, archetypes=selected, **opts)
        assert spec[field] and spec["player_snapshot"] == snap and spec["archetypes"] == focus
    for elite in (0, 1):
        assert cur._fight(pool, 2, elite, selected)["player_snapshot"] == snap
    assert cur.chain_problem(problems, np.array([.99, .01]), selected)["player_snapshot"] == snap
    assert cur.chain_problem(problems, np.array([.99, .01]), ALL[-4:]) is None
    assert solver.sample(2, cur.rng, 1, ALL[-4:]) is None
    candidates = matching_snapshots(starts, selected, "_archetypes")
    assert candidates == [starts[1]] and not matching_snapshots(starts, ALL[-4:], "_archetypes")
    ast = {k: v for k, v in candidates[0].items() if k != "_archetypes"}
    engine.reset_run(FORESTCRAFT_ID, 0, "REPLAY-FOUR", archetypes=selected, act_start=ast)
    assert json.loads(engine.player()["snapshot"])["archetype_run_data"] == json.loads(snap)["archetype_run_data"]


def test_curriculum_recovery_and_exact_mastery(tmp_path):
    cfg = TrainConfig.for_character("FORESTCRAFT")
    cfg.eval_runs = 40
    ensure_archetype_state(tmp_path, cfg)
    def record(v, rate, n):
        st, _ = load_archetype_state(tmp_path)
        picks, phase = sample_eval_archetypes(st, n, v)
        wins = round(rate * n)
        rows = [dict(tag=i, seed=f"EVAL{i:03d}", archetypes=a, finished=True, win=i < wins) for i, a in enumerate(picks)]
        return dict(version=v, time=v, runs=n, expected_runs=n, win_rate=wins/n, archetypes=list(st["focus"]),
                    archetype_phase=phase, archetype_epoch=st["epoch"], eval_cursor=st.get("eval_cursor", 0),
                    archetype_results=rows)
    for v in range(7):
        row = record(v, .7, 40)
        ev = maybe_rotate_archetypes(tmp_path, cfg, row)
        assert ev == maybe_rotate_archetypes(tmp_path, cfg, row)
        assert ev["event"] == ("frontier_rotate" if v < 6 else "enter_all_unlocked")
    # An interrupted round and a misassigned seed cannot count or move the cursor.
    partial = record(7, .9, 40)
    partial["archetype_results"][0]["finished"] = False
    assert maybe_rotate_archetypes(tmp_path, cfg, partial) is None
    invalid = record(8, .9, 40)
    invalid["archetype_results"][0]["archetypes"] = invalid["archetype_results"][1]["archetypes"]
    maybe_rotate_archetypes(tmp_path, cfg, invalid)
    st, _ = load_archetype_state(tmp_path)
    assert st["eval_cursor"] == st["mastery_streak"] == 0
    # Test a cycle cut across evaluation boundaries and an evaluator restart.
    a, _ = sample_eval_archetypes(st, 40, 9)
    b, _ = sample_eval_archetypes(dict(st, eval_cursor=40), 170, 100)
    assert len({tuple(x) for x in a + b}) == 210
    snap = tmp_path / "eval.pt"
    log, _ = _eval_journal(tmp_path / "eval.jsonl")
    stop = threading.Event()
    for v in (9, 10, 11):
        snap.write_bytes(f"evaluated-v{v}".encode())
        row = record(v, .7, 210)
        row["snapshot_sha256"] = _weight_hash(snap)
        if v == 11:
            maybe_rotate_archetypes(tmp_path, cfg, row)  # crash between state and eval.jsonl
            with (tmp_path / "eval.jsonl").open("ab") as f:
                f.write(b'{"version":')
            log, tail = _eval_journal(tmp_path / "eval.jsonl")
            assert tail["version"] == 10
        _finish_round(cfg, tmp_path, row, snap, log, stop)
        _finish_round(cfg, tmp_path, row, snap, log, stop)
        assert stop.is_set() == (v == 11)
    assert (tmp_path / "mastered.pt").read_bytes() == b"evaluated-v11"
    st, _ = load_archetype_state(tmp_path)
    assert st["mastery_streak"] == 3 and st["eval_cursor"] == 630
    assert len((tmp_path / "archetype_rotations.jsonl").read_text().splitlines()) == 8
    assert len((tmp_path / "eval.jsonl").read_text().splitlines()) == 3


def test_calibrator_replaces_unplayable_observations(monkeypatch):
    import calibrate
    good = SimpleNamespace(done=False, stuck=False, num_actions=2)
    stuck = SimpleNamespace(done=False, stuck=True, num_actions=2)
    empty = SimpleNamespace(done=False, stuck=False, num_actions=0)
    done = SimpleNamespace(done=True, stuck=False, num_actions=0)
    class Batch:
        envs = [SimpleNamespace(reset_combat=lambda spec: good) for _ in range(4)]
        def reset(self, specs):
            return [stuck, empty, done, good]
        def step(self, actions):
            assert all(a is None or a in (0, 1) for a in actions)
            return [good if a is not None else None for a in actions]
    monkeypatch.setattr(calibrate, "VecEnv", lambda n: nullcontext(Batch()))
    assert calibrate.sample_obs(5, SimpleNamespace(sample=lambda p: {})) == [good] * 5


def test_forestcraft_mechanic_transitions(engine):
    vocab = engine.vocab()
    def mechanics(o):
        rows = np.flatnonzero((o.tok_ints[:, 0] == TokenKind.COMBAT_STAT) & (o.tok_feats[:, 0] == 5))
        assert len(rows) == 1
        return o.tok_feats[rows[0]]
    def power_keys(o):
        return {vocab[row[1]] for row in o.tok_ints if row[0] == TokenKind.POWER}
    o = engine.reset_combat(fixture_spec(["FOREST_DEFENSE", "FORBIDDEN_DARKMAGE", "PRUDENT_TANUKI",
                                          "MIRACLE_OF_LOVE", "RUFLET_PRIMEVAL_FAIRY"], seed="CHECK2"))
    assert "CARDMOD:ENHANCE_ACTIVE" in power_keys(o)
    o = choose(engine, o, A.PLAY_CARD, "RUFLET")
    assert mechanics(o)[8] == 1
    assert {"CARDMOD:CRYSTALLIZE_ACTIVE", "CARDMOD:ACCELERATE_ACTIVE"} <= power_keys(o)
    o = choose(engine, o, A.PLAY_CARD, "FORBIDDEN_DARKMAGE")
    assert mechanics(o)[7] == 1
    o = choose(engine, o, A.PLAY_CARD, "PRUDENT_TANUKI")
    assert mechanics(o)[4] >= 3
    mode = choose(engine, o, A.PLAY_CARD, "MIRACLE")
    assert len(indices(mode, A.SELECT_CARD)) == 2
    assert choose(engine, mode, A.SELECT_CARD).decision == DecisionKind.COMBAT

    o = engine.reset_combat(fixture_spec(["VERDANT_PRAYER", "FOREST_DEFENSE", "FOREST_ATTACK"], seed="CHECK2"))
    assert not indices(o, A.EVOLVE_CARD)
    o = choose(engine, o, A.PLAY_CARD, "VERDANT_PRAYER")
    o = choose(engine, o, A.EVOLVE_CARD, "FOREST_DEFENSE")
    assert not indices(o, A.SUPER_EVOLVE_CARD)
    o = choose(engine, o, A.END_TURN)
    engine.snapshot(0)
    upgraded = choose(engine, o, A.SUPER_EVOLVE_CARD, "FOREST_ATTACK")
    assert tuple(mechanics(upgraded)[1:4]) == (0, 0, 0)
    restored = engine.restore(0)
    assert tuple(mechanics(restored)[1:4]) == (0, 1, 1) and indices(restored, A.SUPER_EVOLVE_CARD)
    engine.drop(0)


def test_evaluator_commits_real_fixed_seed_results(tmp_path, monkeypatch):
    import multiprocessing as mp
    import time
    import torch
    from sts2rl.evaluator import run_evaluator
    from sts2rl.model import PolicyValueNet

    cfg = TrainConfig.for_character("FORESTCRAFT")
    monkeypatch.setenv("OMP_NUM_THREADS", "1")
    monkeypatch.setenv("OPENBLAS_NUM_THREADS", "1")
    cfg.run_dir = str(tmp_path)
    cfg.model.d, cfg.model.layers, cfg.model.heads = 48, 1, 4
    cfg.eval_runs, cfg.eval_combats = 2, 0
    cfg.eval_workers = cfg.eval_envs = 1
    cfg.eval_nice = 0
    cfg.loop_cut, cfg.stall_turns = True, 12
    ensure_archetype_state(tmp_path, cfg)
    weights = tmp_path / "weights.pt"
    torch.manual_seed(7)
    torch.save(dict(version=1, progress=0., state=PolicyValueNet(cfg.model).state_dict()), weights)
    ctx = mp.get_context("spawn")
    stop = ctx.Event()
    worker = ctx.Process(target=run_evaluator, args=(cfg, str(weights), str(tmp_path), stop))
    worker.start()
    try:
        deadline = time.monotonic() + 100
        while worker.is_alive() and time.monotonic() < deadline and not (tmp_path / "eval.jsonl").exists():
            time.sleep(.2)
        error = tmp_path / "eval_error.txt"
        assert not error.exists(), error.read_text()
        _, row = _eval_journal(tmp_path / "eval.jsonl")
        assert row and row["runs"] == 2
        assert {(r["seed"], tuple(r["archetypes"]), r["finished"]) for r in row["archetype_results"]} == {
            (s, tuple(FOCUS), True) for s in ("EVAL000", "EVAL001")}
    finally:
        stop.set()
        worker.join(timeout=15)
        if worker.is_alive():
            worker.kill()
            worker.join()


def test_collector_follows_the_learner_curriculum(tmp_path):
    import time
    from sts2rl.archetypes import state_path
    from sts2rl.bridge import BridgeServer, archetypes_loop

    cfg = TrainConfig.for_character("FORESTCRAFT")
    leader, collector = tmp_path / "learner", tmp_path / "sampler"
    ensure_archetype_state(leader, cfg)
    token = bytes(range(32))
    bridge = BridgeServer("127.0.0.1", 0, token, lambda _: None, tmp_path / "weights", state_path(leader))
    stop, status = threading.Event(), {}
    worker = threading.Thread(target=archetypes_loop,
                              args=("127.0.0.1", bridge.sock.getsockname()[1], token, collector, cfg.character, stop, status),
                              daemon=True)
    worker.start()
    try:
        for epoch in (0, 1):
            deadline = time.monotonic() + 8
            while status.get("archetype_epoch") != epoch and time.monotonic() < deadline:
                time.sleep(.05)
            received, _ = load_archetype_state(collector)
            assert received == load_archetype_state(leader)[0]
            if epoch == 0:
                row = dict(version=1, time=1, runs=48, win_rate=1., archetypes=FOCUS,
                           archetype_epoch=0, archetype_phase="frontier", res="1" * 48, stuck=0)
                assert maybe_rotate_archetypes(leader, cfg, row)["event"] == "frontier_rotate"
    finally:
        stop.set()
        worker.join(timeout=5)
        bridge.sock.close()


def test_remote_actor_weights_match_published_version(tmp_path):
    import io
    import struct
    import torch
    from sts2rl.bridge import BridgeServer, _connect, _recv_exact
    from sts2rl.train import publish

    net, token = torch.nn.Linear(3, 2), bytes(range(32))
    path = tmp_path / "learner.pt"
    bridge = BridgeServer("127.0.0.1", 0, token, lambda _: None, path)
    extra = {"ema_state": {"weight": torch.zeros_like(net.weight)}, "co_state": {"scale": torch.tensor(3)}}
    try:
        for version, compact in enumerate((False, True)):
            wire = publish(net, path, version, .4, .2, extra, actor_weights_only=compact)
            full = torch.load(path)
            bridge.set_version(version, wire)
            publish(net, path, version + 1, .5)
            with _connect("127.0.0.1", bridge.sock.getsockname()[1], token, b"W") as sock:
                sock.settimeout(5)
                sock.sendall(struct.pack("<q", -1))
                advertised, size = struct.unpack("<qQ", _recv_exact(sock, 16))
                received = torch.load(io.BytesIO(_recv_exact(sock, size)))
            assert advertised == received["version"] == version
            assert "ema_state" in full and ("ema_state" in received) == (not compact)
            assert received["progress"] == .4 and received["shaping"] == .2
            assert torch.equal(received["co_state"]["scale"], extra["co_state"]["scale"])
            for name, value in full["state"].items():
                assert torch.equal(received["state"][name], value)
    finally:
        bridge.sock.close()


def test_relay_weight_delta_and_full_recovery(tmp_path):
    import asyncio
    import hashlib
    import importlib.util
    import os
    from pathlib import Path
    from sts2rl.bridge import weights_loop
    from sts2rl.weight_delta import unpack_weights

    script = Path(__file__).resolve().parents[2] / "tools/remote/collector_relay.py"
    spec = importlib.util.spec_from_file_location("collector_relay", script)
    relay_module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(relay_module)

    async def check():
        token = bytes(range(32))
        relay = relay_module.CollectorRelay(0, token)
        data = bytearray(os.urandom(64000))
        status, stop = {}, threading.Event()
        path = tmp_path / "remote.pt"
        async with await asyncio.start_server(relay.serve, "127.0.0.1", 0) as server:
            port = server.sockets[0].getsockname()[1]
            client = threading.Thread(target=weights_loop, args=("127.0.0.1", port, token, path, stop, status, True),
                                      daemon=True)
            client.start()
            try:
                for version in range(4):
                    if version == 2:
                        path.write_bytes(b"damaged base")
                    if version == 3:
                        data.extend(b"changed length")
                    data[8] = version
                    raw = bytes(data)
                    digest = hashlib.sha256(raw).digest()
                    async with relay.updated:
                        relay.recent[version] = digest, raw
                        relay.latest = version, raw
                        relay.packed.clear()
                        relay.updated.notify_all()
                    while status.get("version") != version:
                        await asyncio.sleep(.01)
                    assert path.read_bytes() == raw
                    assert status["weight_delta"] == (version == 1)
                    if version == 1:
                        assert status["weight_wire_bytes"] < len(raw) // 10
                with pytest.raises(ValueError):
                    unpack_weights(b"", len(data), digest, False)
            finally:
                stop.set()
                # Wake a client already waiting for the next publication.
                async with relay.updated:
                    relay.latest = 4, raw
                    relay.recent[4] = digest, raw
                    relay.packed.clear()
                    relay.updated.notify_all()
                await asyncio.to_thread(client.join, 5)

    asyncio.run(asyncio.wait_for(check(), 18))

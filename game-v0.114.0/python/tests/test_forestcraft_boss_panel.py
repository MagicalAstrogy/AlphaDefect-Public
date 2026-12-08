import json

import numpy as np

from sts2env.protocol import ActionKind, TokenKind, Zone
from sts2rl.archetypes import FORESTCRAFT_ID, verified_boss_route
from test_forestcraft import engine, fixture_spec


def test_native_setting_resets_and_controls_combat_practice(engine):
    seed = "FORESTCRAFT-BOSS-COURSE"
    ordinary = engine.reset_run(FORESTCRAFT_ID, 10, seed, snapshots=True)
    changed = engine.reset_run(FORESTCRAFT_ID, 10, seed, snapshots=True, shadowverse_bosses=True)
    route = changed.extra["shadowverse_boss_route"]
    assert verified_boss_route(route)
    vocab = engine.vocab()
    assert vocab[changed.header[16]] == "ENCOUNTER." + route[0][0]
    snapshot = engine.player()["snapshot"]
    assert json.loads(snapshot)["shadowverse_bosses"] is True
    for act in range(3):
        spec = fixture_spec(ascension=10, act=act, encounter="boss", seed=seed, player_snapshot=snapshot)
        combat = engine.reset_combat(spec)
        assert vocab[combat.header[16]] == "ENCOUNTER." + route[act][0]
        assert np.any((combat.tok_ints[:, 0] == TokenKind.CARD) & (combat.tok_ints[:, 2] == Zone.ENEMY))
    normal_again = engine.reset_run(FORESTCRAFT_ID, 10, seed, snapshots=True)
    for attr in ("header", "tok_ints", "tok_feats", "tok_priv", "cand_ints", "cand_feats"):
        np.testing.assert_array_equal(getattr(normal_again, attr), getattr(ordinary, attr))
    assert "shadowverse_boss_route" not in (normal_again.extra or {})


def test_all_boss_builds_supply_visible_hands(engine):
    vocab = engine.vocab()
    builds = [x for x in vocab if x.startswith("ENCOUNTER.SHADOWVERSEBYDMOD_ENCOUNTER_DOWNFALL_")]
    assert len(builds) == 28
    for name in builds:
        spec = fixture_spec(ascension=10, encounter=name, shadowverse_bosses=True, seed="FOREST-HAND")
        o = engine.reset_combat(spec)
        ti, tf = o.tok_ints, o.tok_feats
        enemy = ti[:, 2] == Zone.ENEMY
        held = enemy & (ti[:, 0] == TokenKind.CARD)
        assert np.any(held) and np.all(ti[held, 1] > 1), name
        assert all(vocab[k].startswith("CARD.") for k in ti[held, 1])
        assert np.all(ti[ti[held, 3], 0] == TokenKind.CREATURE)
        assert np.all(tf[held, 5] > 0), name
        assert len(set(zip(ti[held, 3], tf[held, 5]))) == held.sum(), name
        assert np.any(enemy & (ti[:, 0] == TokenKind.RELIC))
        np.testing.assert_array_equal(o.tok_priv[held], 0)
        end = np.flatnonzero(o.cand_ints[:, 0] == ActionKind.END_TURN)
        assert len(end) == 1 and not engine.step(int(end[0])).stuck

def test_haven_duo_reports_each_target_and_actor(engine):
    encounter = "SHADOWVERSEBYDMOD_ENCOUNTER_DOWNFALL_HAVEN_AMULET_ENCOUNTER"
    obs = engine.reset_combat(fixture_spec(encounter=encounter, shadowverse_bosses=True, ascension=10))
    ti, tf = obs.tok_ints, obs.tok_feats
    panel = np.flatnonzero((ti[:, 0] == TokenKind.OPTION) & (ti[:, 2] == Zone.ENEMY) & (tf[:, 24] == 1)
                           & (tf[:, 14] == 5))
    assert len(panel) == 2
    assert set(tf[panel, 25]) == {0, 1}  # Which boss the player faces.
    assert set(tf[panel, 28]) == {0, 1}  # Which boss acts first this round.
    for i in panel:
        owner = ti[i, 3]
        assert ti[owner, 1] == ti[i, 1] and ti[owner, 0] == TokenKind.CREATURE
        assert tf[owner, 8] == tf[i, 12]
        queue = (ti[:, 0] == TokenKind.CARD) & (ti[:, 2] == Zone.ENEMY) & (ti[:, 3] == owner)
        assert queue.any() and np.all(ti[queue, 4] == ti[owner, 1])


def test_salvation_exposes_each_hand_cards_relative_position(engine):
    encounter = "SHADOWVERSEBYDMOD_ENCOUNTER_DOWNFALL_HAVEN_CREST_ENCOUNTER"
    obs = engine.reset_combat(fixture_spec(encounter=encounter, shadowverse_bosses=True, ascension=10))
    ti, tf = obs.tok_ints, obs.tok_feats
    marker = engine.vocab().index("CARD.SHADOWVERSEBYDMOD_CARD_DOWNFALL_DESPAIR_SALVATION")
    hand = np.flatnonzero((ti[:, 0] == TokenKind.CARD) & (ti[:, 2] == Zone.HAND))
    marker_pos, = np.flatnonzero(ti[hand, 1] == marker)
    for position, owner in enumerate(hand):
        row, = np.flatnonzero((ti[:, 0] == TokenKind.POWER) & (ti[:, 1] == marker) & (ti[:, 3] == owner))
        assert tf[row, 0] == position - marker_pos
        assert tf[row, 2] == (position < marker_pos)
        assert tf[row, 3] == (position > marker_pos)


def test_fixed_deal_survives_extra_draw_and_resets_to_workshop_rules(engine):
    # Hitting Nine Dragons triggers Centennial Puzzle. The retail control must draw
    # three extra cards so this regression can't pass just by repeating the same line.
    encounter = "SHADOWVERSEBYDMOD_ENCOUNTER_DOWNFALL_DRAGON_NINE_ENCOUNTER"
    spec = fixture_spec(ascension=10, encounter=encounter, shadowverse_bosses=True,
                        cards=[{"id": "STRIKE_IRONCLAD"}] * 10, seed="FIXED-DEAL-PUZZLE")

    def second_hand(hit, **options):
        obs = engine.reset_combat(dict(spec, **options))
        if hit:
            play = next(i for i, c in enumerate(obs.cand_ints) if c[0] == ActionKind.PLAY_CARD)
            obs = engine.step(play)
        end, = np.flatnonzero(obs.cand_ints[:, 0] == ActionKind.END_TURN)
        obs = engine.step(int(end))
        assert not obs.done and not obs.stuck
        engine._proc.send({"op": "state"})
        state = json.loads(engine._proc.recv())
        assert state["round"] == 2
        boss, = state["boss_hands"]
        return boss["cards"]

    assert second_hand(True, fixed_boss_hands=True) == second_hand(False, fixed_boss_hands=True)
    assert len(second_hand(True)) == len(second_hand(False)) + 3

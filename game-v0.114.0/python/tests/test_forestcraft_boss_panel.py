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


def test_all_twenty_boss_builds_supply_visible_hands(engine):
    vocab = engine.vocab()
    builds = [x for x in vocab if x.startswith("ENCOUNTER.SHADOWVERSEBYDMOD_ENCOUNTER_DOWNFALL_")]
    assert len(builds) == 20
    for name in builds:
        spec = fixture_spec(ascension=10, encounter=name, shadowverse_bosses=True, seed="FOREST-HAND")
        o = engine.reset_combat(spec)
        ti, tf = o.tok_ints, o.tok_feats
        enemy = ti[:, 2] == Zone.ENEMY
        held = enemy & (ti[:, 0] == TokenKind.CARD)
        assert np.any(held) and np.all(ti[held, 1] > 1), name
        assert all(vocab[k].startswith("CARD.") for k in ti[held, 1])
        assert np.all(ti[ti[held, 3], 0] == TokenKind.CREATURE)
        assert np.all(tf[held, 5] > 0) and len(set(tf[held, 5])) == held.sum()
        assert np.any(enemy & (ti[:, 0] == TokenKind.RELIC))
        np.testing.assert_array_equal(o.tok_priv[held], 0)
        end = np.flatnonzero(o.cand_ints[:, 0] == ActionKind.END_TURN)
        assert len(end) == 1 and not engine.step(int(end[0])).stuck

import pytest

from sts2env.protocol import ActionKind, TokenKind, Zone
from sts2rl.actor import _enemy_left
from sts2rl.azmcts import enemy_hp
from test_forestcraft import choose, engine, fixture_spec


def test_search_and_future_labels_measure_the_enemy_after_an_allied_summon(engine):
    initial = engine.reset_combat(fixture_spec(["SYNCHRONOUS_HEARTS", "FOREST_ATTACK"], relics=["LANTERN"]))
    summoned = choose(engine, initial, ActionKind.PLAY_CARD, "SYNCHRONOUS")
    allies = (summoned.tok_ints[:, 0] == TokenKind.CREATURE) & (summoned.tok_ints[:, 2] == Zone.ALLY)
    assert (allies & (summoned.tok_feats[:, 5] == 0) & (summoned.tok_feats[:, 3] > 0)).sum() == 2
    assert enemy_hp(summoned) == enemy_hp(initial)

    attacked = choose(engine, summoned, ActionKind.RIGHT_CLICK_POWER, "MINION_ATTACK_ACTION")
    foes = (attacked.tok_ints[:, 0] == TokenKind.CREATURE) & (attacked.tok_ints[:, 2] == Zone.ENEMY)
    living = foes & (attacked.tok_feats[:, 3] > 0)
    hp, maximum = attacked.tok_feats[living, :2].sum(axis=0)
    assert 0 < hp < maximum
    assert enemy_hp(attacked) == (hp, maximum)
    assert _enemy_left(attacked) == pytest.approx(hp / maximum)

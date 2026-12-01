"""Check v30 card previews against the next native combat frame."""
from sts2env.protocol import ActionKind as A, TokenKind, Zone
from test_forestcraft import choose, engine, fixture_spec, hand_size, indices


def creature_stat(obs, zone, column):
    entities = (obs.tok_ints[:, 0] == TokenKind.CREATURE) & (obs.tok_ints[:, 2] == zone)
    return obs.tok_feats[entities, column].sum()


def test_amulet_keeps_its_source_after_the_click_is_spent(engine):
    source = {"id": "SHADOWVERSEBYDMOD_CARD_DARKHAVEN_GRACE", "upgrades": 1}
    obs = engine.reset_combat(fixture_spec([source, "FOREST_ATTACK", "FOREST_DEFENSE"]))
    action = indices(obs, A.PLAY_CARD, "DARKHAVEN_GRACE")[0]
    expected_id = obs.tok_ints[obs.cand_ints[action, 1], 1]
    obs = engine.step(action)
    selected = choose(engine, obs, A.CLICK_AMULET)
    after = choose(engine, selected, A.SELECT_CARD)
    assert not indices(after, A.CLICK_AMULET)
    for frame in (obs, after):
        orb, = (frame.tok_ints[:, 0] == TokenKind.ORB).nonzero()[0]
        assert frame.tok_ints[orb, 4] == expected_id
        assert tuple(frame.tok_feats[orb, 4:6]) == (1, 0)


def test_wisp_stops_after_two_completed_plays_including_replays(engine):
    spec = fixture_spec(["FAIRY_WISP"] * 5, encounter="CEREMONIAL_BEAST_BOSS", potions=["DUPLICATOR"])
    obs = engine.reset_combat(spec)
    for play, expected in enumerate((1, 1, 0)):
        if play == 1:
            obs = choose(engine, obs, A.USE_POTION, "DUPLICATOR")
        action = indices(obs, A.PLAY_CARD, "FAIRY_WISP")[0]
        assert tuple(obs.cand_feats[action, [6, 8]]) == (expected, expected)
        after = engine.step(action)
        assert creature_stat(obs, Zone.ENEMY, 0) - creature_stat(after, Zone.ENEMY, 0) == expected
        assert creature_stat(after, Zone.ALLY, 2) - creature_stat(obs, Zone.ALLY, 2) == expected
        obs = after
    obs = choose(engine, obs, A.END_TURN)
    action = indices(obs, A.PLAY_CARD, "FAIRY_WISP")[0]
    assert tuple(obs.cand_feats[action, [6, 8]]) == (1, 1)


def test_springbloom_draw_and_accelerated_oberon_attack(engine):
    obs = engine.reset_combat(fixture_spec(["SPRINGBLOOM_FAIRY"] * 7, encounter="CEREMONIAL_BEAST_BOSS"))
    action = indices(obs, A.PLAY_CARD, "SPRINGBLOOM")[0]
    assert tuple(obs.cand_feats[action, [8, 13]]) == (0, 1)
    after = engine.step(action)
    assert hand_size(after) == hand_size(obs)
    assert creature_stat(after, Zone.ALLY, 2) == creature_stat(obs, Zone.ALLY, 2)
    obs = engine.reset_combat(fixture_spec(["VERDANT_PRAYER", "FOREST_DEFENSE", "OBERON"],
                                          seed="CHECK2", encounter="CEREMONIAL_BEAST_BOSS"))
    for kind, label in ((A.PLAY_CARD, "VERDANT_PRAYER"), (A.EVOLVE_CARD, "FOREST_DEFENSE"),
                        (A.END_TURN, ""), (A.SUPER_EVOLVE_CARD, "OBERON")):
        obs = choose(engine, obs, kind, label)
    action = indices(obs, A.PLAY_CARD, "OBERON")[0]
    assert tuple(obs.cand_feats[action, [5, 6, 13]]) == (0, 0, 1)
    attack = engine.step(action)
    assert hand_size(attack) == hand_size(obs)
    assert creature_stat(attack, Zone.ENEMY, 0) == creature_stat(obs, Zone.ENEMY, 0)
    action = indices(attack, A.PLAY_CARD, "OBERON")[0]
    damage, hits, total = attack.cand_feats[action, 4:7]
    assert damage > 0 and hits == 2 and total == damage * hits
    assert creature_stat(attack, Zone.ENEMY, 0) - creature_stat(engine.step(action), Zone.ENEMY, 0) == total

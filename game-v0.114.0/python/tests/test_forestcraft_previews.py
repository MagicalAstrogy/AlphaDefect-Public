"""Check v30 card previews against the next native combat frame."""
import pytest

from fixtures.forestcraft_boss_panel_states import setup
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


def test_minion_hit_uses_acting_creature_and_removes_finished_intent(engine):
    # The two Synchronous Hearts summons have different Strength. Bring the
    # attacking toad below six HP with a nonlethal Hamlet activation first.
    obs = engine.reset_combat(fixture_spec(["SYNCHRONOUS_HEARTS", "HAMLET_OF_UNKILLING", "HAMLET_OF_UNKILLING"],
                                           relics=["LANTERN"], potions=["ENERGY_POTION"]))
    obs = choose(engine, obs, A.USE_POTION)
    obs = choose(engine, obs, A.PLAY_CARD, "SYNCHRONOUS")
    obs = choose(engine, obs, A.PLAY_CARD, "HAMLET")
    attacks = indices(obs, A.RIGHT_CLICK_POWER, "MINION_ATTACK_ACTION")
    assert sorted(set(obs.cand_feats[attacks, 4])) == [1, 6]
    target = max((int(obs.cand_ints[i, 2]) for i in attacks), key=lambda i: obs.tok_feats[i, 8])
    slot = obs.tok_ints[target, 4]

    def action_to(frame, kind, label):
        return [i for i in indices(frame, kind, label)
                if frame.tok_ints[frame.cand_ints[i, 2], 4] == slot]

    for activation in range(2):
        if activation:
            obs = choose(engine, obs, A.PLAY_CARD, "HAMLET")
        hamlet, = action_to(obs, A.RIGHT_CLICK_POWER, "HAMLET")
        hp = obs.tok_feats[obs.cand_ints[hamlet, 2], 0]
        assert obs.cand_feats[hamlet, 7] == 0
        obs = engine.step(hamlet)
        attack = action_to(obs, A.RIGHT_CLICK_POWER, "MINION_ATTACK_ACTION")[0]
        assert obs.tok_feats[obs.cand_ints[attack, 2], 0] == max(1, hp - 9)
    strong = max(action_to(obs, A.RIGHT_CLICK_POWER, "MINION_ATTACK_ACTION"), key=lambda i: obs.cand_feats[i, 4])
    assert tuple(obs.cand_feats[strong, 4:8]) == (6, 1, 6, 1)
    baseline = obs.cand_feats[indices(obs, A.END_TURN)[0], 10]
    forecast = obs.cand_feats[strong, 10:12].copy()
    assert forecast[0] < baseline
    after = engine.step(strong)
    end, = indices(after, A.END_TURN)
    assert tuple(forecast) == tuple(after.cand_feats[end, 10:12])


def test_amulet_block_and_temporary_health_match_native_settlement(engine):
    for source, column, expected in (("TIMEPIECE_OF_PERFECTION", 2, 9), ("DARKHAVEN_GRACE", 0, 1)):
        obs = engine.reset_combat(fixture_spec([source, "FOREST_DEFENSE"], hp=45))
        obs = choose(engine, obs, A.PLAY_CARD, source)
        click, = indices(obs, A.CLICK_AMULET)
        assert obs.cand_feats[click, 8] == (expected if column == 2 else 0)
        forecast = obs.cand_feats[click, 10:12].copy()
        before = creature_stat(obs, Zone.ALLY, column)
        obs = engine.step(click)
        if indices(obs, A.SELECT_CARD):
            obs = choose(engine, obs, A.SELECT_CARD)
        assert creature_stat(obs, Zone.ALLY, column) - before == expected
        end, = indices(obs, A.END_TURN)
        assert tuple(forecast) == tuple(obs.cand_feats[end, 10:12])


def test_evolution_only_counts_its_immediate_upgrade_trigger(engine):
    for kind in (A.EVOLVE_CARD, A.SUPER_EVOLVE_CARD):
        obs = engine.reset_combat(fixture_spec(["MERCIFUL_ATTENDANT", "VERDANT_PRAYER", "FOREST_DEFENSE"],
                                               relics=["LANTERN"], hp=45))
        obs = choose(engine, obs, A.PLAY_CARD, "MERCIFUL")
        obs = choose(engine, obs, A.PLAY_CARD, "VERDANT")
        evolve, = indices(obs, kind, "FOREST_DEFENSE")
        assert obs.cand_feats[evolve, 8] == 0
        hp = creature_stat(obs, Zone.ALLY, 0)
        after = engine.step(evolve)
        assert creature_stat(after, Zone.ALLY, 0) == hp + 1
        end, = indices(after, A.END_TURN)
        assert tuple(obs.cand_feats[evolve, 10:12]) == tuple(after.cand_feats[end, 10:12])


def test_forest_hand_resources_match_cards_entering_the_hand(engine):
    obs = engine.reset_combat(fixture_spec(["BABY_CARBUNCLE", "FAIRY_TAMER", "FAIRY_CONVOCATION",
                                            "FOREST_ATTACK", "NATURES_GUIDANCE"]))
    obs = choose(engine, obs, A.PLAY_CARD, "FOREST_ATTACK")
    index, = indices(obs, A.PLAY_CARD, "BABY_CARBUNCLE")
    assert obs.cand_feats[index, 12] == 2
    index, = indices(obs, A.PLAY_CARD, "NATURES_GUIDANCE")
    assert obs.cand_feats[index, 13] == 1
    index, = indices(obs, A.PLAY_CARD, "FAIRY_TAMER")
    assert tuple(obs.cand_feats[index, [8, 13]]) == (4, 2)
    after = engine.step(index)
    assert hand_size(after) - (hand_size(obs) - 1) == 2
    assert creature_stat(after, Zone.ALLY, 2) - creature_stat(obs, Zone.ALLY, 2) == 4


def test_generated_cards_respect_hand_slots_on_play_and_on_super_evolution(engine):
    obs = engine.reset_combat(fixture_spec(["FAIRY_CONVOCATION"] * 22, relics=["BAG_OF_PREPARATION"] * 6))
    assert obs.header[27] == 0
    action = indices(obs, A.PLAY_CARD, "FAIRY_CONVOCATION")[0]
    assert obs.cand_feats[action, 13] == 1
    assert hand_size(engine.step(action)) == hand_size(obs)

    obs = engine.reset_combat(fixture_spec(["NIGHT_OF_THE_LIVING_DOG", "FOREST_DEFENSE"]))
    evolve, = indices(obs, A.SUPER_EVOLVE_CARD, "NIGHT_OF_THE_LIVING_DOG")
    assert obs.cand_feats[evolve, 13] == 3
    assert hand_size(engine.step(evolve)) == hand_size(obs) + 3


@pytest.mark.parametrize("replay", [False, True])
def test_royal_enhance_pressure_preview_matches_remaining_triggers(engine, replay):
    spec = setup("ROYAL_ENHANCE", 2, "TEST-ROYAL-PRESSURE", "STRIKE_IRONCLAD", 16)
    if replay:
        spec["potions"] = ["DUPLICATOR"]
    obs = engine.reset_combat(spec)
    if replay:
        obs = choose(engine, obs, A.USE_POTION, "DUPLICATOR")

    pressure = engine.vocab().index("CARD.SHADOWVERSEBYDMOD_CARD_DOWNFALL_ENHANCE_PRESSURE")

    def pressure_in_hand(frame):
        return ((frame.tok_ints[:, 0] == TokenKind.CARD) & (frame.tok_ints[:, 1] == pressure)
                & (frame.tok_ints[:, 2] == Zone.HAND)).sum()

    for new_turn, expected in ((False, 1), (False, 0), (True, 0)):
        if new_turn:
            obs = choose(engine, obs, A.END_TURN)
        action = indices(obs, A.PLAY_CARD, "STRIKE_IRONCLAD")[0]
        assert tuple(obs.cand_feats[action, 12:14]) == (0, expected)
        after = engine.step(action)
        assert pressure_in_hand(after) - pressure_in_hand(obs) == expected
        assert hand_size(after) - hand_size(obs) + 1 == expected
        obs = after


def test_frantic_escape_preview_applies_earth_digger_once(engine):
    obs = engine.reset_combat(setup("RUNE_EARTH", 1, "TEST-EARTH-DIGGER", "STRIKE_IRONCLAD", 12))
    vocab = engine.vocab()
    sigil = vocab.index("MONSTER.SHADOWVERSEBYDMOD_MONSTER_DOWNFALL_RUNE_MINION")
    escape = vocab.index("CARD.FRANTIC_ESCAPE")

    # Four hits break the starting sigil through its three Slippery charges.
    for hit in range(4):
        if hit == 3:
            obs = choose(engine, obs, A.END_TURN)
        action = next(i for i in indices(obs, A.PLAY_CARD, "STRIKE_IRONCLAD")
                      if obs.tok_ints[obs.cand_ints[i, 2], 1] == sigil)
        assert tuple(obs.cand_feats[action, 12:14]) == (0, 0)
        obs = engine.step(action)
    escape_zones = {zone for kind, model, zone, *_ in obs.tok_ints if kind == TokenKind.CARD and model == escape}
    assert escape_zones == {Zone.DRAW, Zone.DISCARD}

    for expected in (1, 0):
        for _ in range(4):
            escapes = indices(obs, A.PLAY_CARD, "FRANTIC_ESCAPE")
            if escapes:
                break
            obs = choose(engine, obs, A.END_TURN)
        assert escapes
        action = escapes[0]
        assert tuple(obs.cand_feats[action, 12:14]) == (expected, expected)
        cost = obs.tok_feats[obs.cand_ints[action, 1], 0]
        after = engine.step(action)
        assert after.tok_feats[0, 6] - obs.tok_feats[0, 6] + cost == expected
        assert hand_size(after) - hand_size(obs) + 1 == expected
        obs = after

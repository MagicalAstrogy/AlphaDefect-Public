import pytest

from fixtures.forestcraft_boss_panel_states import mysterian, panel, setup, stun_cases
from sts2env.protocol import ActionKind, TokenKind, Zone
from test_forestcraft import engine, fixture_spec, hand_size, indices


def test_both_mysterian_body_orders_preserve_one_live_boss_hand(engine):
    mysterian(engine, engine.vocab())


def test_native_whistle_stun_preserves_hand_and_exposes_aura_only_damage(engine):
    stun_cases(engine, engine.vocab())


@pytest.mark.parametrize("encounter,act,end_turns,minion,damage", [
    ("ROYAL_ACT_ONE", 0, 6, "SOLDIER", [7, 7, 10, 10]),
    ("PORTAL_PUPPET", 2, 0, "PORTAL_LLOYD", [3]),
])
def test_soldier_single_hit_matches_displayed_damage(engine, encounter, act, end_turns, minion, damage):
    obs = engine.reset_combat(setup(encounter, act, "DWF-DEV-SOLDIER-DISPLAY-" + encounter, "DEFEND_IRONCLAD", 24))
    for _ in range(end_turns):
        end, = (i for i, kind in enumerate(obs.cand_ints[:, 0]) if kind == ActionKind.END_TURN)
        obs = engine.step(end)
    ident = engine.vocab().index("MONSTER.SHADOWVERSEBYDMOD_MONSTER_DOWNFALL_" + minion)
    totals = []
    for i, (kind, model, *_) in enumerate(obs.tok_ints):
        if kind != TokenKind.CREATURE or model != ident:
            continue
        single, hits, total = obs.tok_feats[i, 6:9]
        assert (single, hits) == (total, 1)
        moves = [obs.tok_feats[j] for j, (k, _, _, owner, _) in enumerate(obs.tok_ints)
                 if k == TokenKind.MOVE and owner == i and obs.tok_feats[j, 0] == 0]
        move, = moves
        assert tuple(move[4:7]) == (1, total, total)
        assert tuple(move[22:25]) == (total, 1, total)
        totals.append(total)
    assert sorted(totals) == damage


def power_public_values(obs, vocab, power, owner_zone):
    name = f"POWER.SHADOWVERSEBYDMOD_POWER_DOWNFALL_{power}_POWER"
    rows = [obs.tok_feats[i] for i, (kind, ident, zone, owner, _) in enumerate(obs.tok_ints)
            if kind == TokenKind.POWER and vocab[ident] == name and zone == owner_zone
            and owner >= 0 and obs.tok_ints[owner, 0] == TokenKind.CREATURE]
    assert all(row[8] == 0 for row in rows)
    return [tuple(row[23:27]) for row in rows]


def named_card_action(obs, vocab, kind, name, target=None):
    return next(i for i, (action, source, dest, *_) in enumerate(obs.cand_ints)
                if action == kind and source >= 0 and vocab[obs.tok_ints[source, 1]] == name
                and (target is None or dest == target))


@pytest.mark.parametrize("color,code,first_boss_block", [("WHITE", 1, 4), ("BLACK", 0, 5)])
def test_downfall_chapter_observes_native_facing_and_turn_reversal(engine, color, code, first_boss_block):
    name = "CARD.SHADOWVERSEBYDMOD_CARD_DOWNFALL_"
    spec = setup("PORTAL_DESTRUCTION", 1, "DWF-PORTAL-PUBLIC-FACING-20261130", "DEFEND_IRONCLAD", 24)
    obs = engine.reset_combat(spec)
    vocab = engine.vocab()
    assert power_public_values(obs, vocab, "CHAPTER_FACING", Zone.ALLY) == [(0, 0, 0, 0)]
    obs = engine.step(named_card_action(obs, vocab, ActionKind.PLAY_CARD, name + "WHITE_BLACK_CHAPTER"))
    obs = engine.step(named_card_action(obs, vocab, ActionKind.SELECT_CARD, name + f"CHAPTER_{color}_CHOICE"))
    for index, kind in enumerate(obs.cand_ints[:, 0]):
        if kind == ActionKind.CONFIRM_SELECTION:
            obs = engine.step(index)
            break
    assert power_public_values(obs, vocab, "CHAPTER_FACING", Zone.ALLY) == [(code, 0, 0, 0)]
    end, = (i for i, kind in enumerate(obs.cand_ints[:, 0]) if kind == ActionKind.END_TURN)
    obs = engine.step(end)
    _, boss, _ = panel(obs)
    assert power_public_values(obs, vocab, "CHAPTER_FACING", Zone.ALLY) == [(1 - code, 0, 0, 0)]
    assert obs.tok_feats[boss, 2] == first_boss_block
    assert not obs.tok_priv.any()


@pytest.mark.parametrize("seed_suffix,first_gift,first_draw,settled_hp", [
    (3, (0, 1, 0, 0), 5, (1414, 536)),
    (1, (0, 0, 1, 0), 5, (1500, 544)),
    (2, (0, 0, 0, 1), 4, (1500, 536)),
])
def test_downfall_artifact_observes_each_granted_crest(engine, seed_suffix, first_gift, first_draw, settled_hp):
    spec = setup("PORTAL_ARTIFACT", 2, f"DWF-PORTAL-PUBLIC-GIFTS-20261130-{seed_suffix}", "STRIKE_IRONCLAD", 24)
    obs = engine.reset_combat(spec)
    vocab = engine.vocab()
    assert power_public_values(obs, vocab, "PORTAL_GIFT", Zone.ENEMY) == [first_gift]
    assert hand_size(obs) == first_draw
    for _ in range(2):
        _, boss, _ = panel(obs)
        obs = engine.step(named_card_action(obs, vocab, ActionKind.PLAY_CARD, "CARD.STRIKE_IRONCLAD", boss))
    _, boss, _ = panel(obs)
    assert obs.tok_feats[boss, 0] == 536
    end, = (i for i, kind in enumerate(obs.cand_ints[:, 0]) if kind == ActionKind.END_TURN)
    after = engine.step(end)
    _, boss, _ = panel(after)
    assert power_public_values(after, vocab, "PORTAL_GIFT", Zone.ENEMY) == [first_gift]
    assert (after.hp, after.tok_feats[boss, 0]) == settled_hp
    assert not after.tok_priv.any()


def assert_end_turn_loss(engine, obs, expected):
    player, = (i for i, (kind, *_rest) in enumerate(obs.tok_ints)
               if kind == TokenKind.CREATURE and obs.tok_feats[i, 5])
    action, = (i for i, kind in enumerate(obs.cand_ints[:, 0]) if kind == ActionKind.END_TURN)
    assert obs.tok_feats[player, 17] == expected
    assert obs.cand_feats[action, 10] == expected
    after = engine.step(action)
    assert after.in_combat and not after.stuck
    assert obs.hp - after.hp == expected
    return after


def test_end_turn_forecasts_mysterian_shared_hand_once(engine):
    obs = engine.reset_combat(setup("RUNE_MYSTERIAN", 2, "MYSTERIAN-BODY-PAIR", "DEFEND_IRONCLAD", 24))
    first_moves = [obs.tok_feats[i, 8] for i, (kind, _, zone, *_) in enumerate(obs.tok_ints)
                   if kind == TokenKind.CREATURE and zone == Zone.ENEMY]
    assert first_moves == [4, 4]
    for expected in (23, 1, 15):
        _, _, summary = panel(obs)
        assert summary[12] == expected
        obs = assert_end_turn_loss(engine, obs, expected)


def test_end_turn_forecasts_effect_damage_after_block(engine):
    vocab = engine.vocab()
    obs = engine.reset_combat(setup("PORTAL_DESTRUCTION", 1, "DOWNFALL-END-TURN-PREVIEW", "DEFEND_IRONCLAD", 24))
    for direct_damage, expected in ((6, 0), (22, 14)):
        action = next(i for i, (kind, source, *_) in enumerate(obs.cand_ints)
                      if kind == ActionKind.PLAY_CARD and vocab[obs.tok_ints[source, 1]] == "CARD.DEFEND_IRONCLAD")
        obs = engine.step(action)
        _, _, summary = panel(obs)
        assert summary[12] == direct_damage
        obs = assert_end_turn_loss(engine, obs, expected)


@pytest.mark.parametrize("deck_size", [1, 20])
def test_mysterian_random_attack_previews_damage_to_the_active_body(engine, deck_size):
    card = "SHADOWVERSEBYDMOD_CARD_CASSIOPEIA"
    obs = engine.reset_combat(setup("RUNE_MYSTERIAN", 2, "MYSTERIAN-RANDOM-PREVIEW", card, deck_size))
    vocab = engine.vocab()

    def bodies(o):
        return {
            int(o.tok_ints[i, 1]): (int(hp + block), bool(hittable))
            for i, (hp, _, block, alive, hittable, *_) in enumerate(o.tok_feats)
            if o.tok_ints[i, 0] == TokenKind.CREATURE and o.tok_ints[i, 2] == Zone.ENEMY and alive
        }

    before = bodies(obs)
    active, = (key for key, (_, hittable) in before.items() if hittable)
    resting, = (key for key, (_, hittable) in before.items() if not hittable)
    index = next(i for i, (kind, source, target, *_) in enumerate(obs.cand_ints)
                 if kind == ActionKind.PLAY_CARD and target == -1
                 and vocab[obs.tok_ints[source, 1]] == f"CARD.{card}")
    damage_per_hit, hits, total_damage = obs.cand_feats[index, 4:7]
    assert damage_per_hit > 0
    assert hits == hand_size(obs) - 1
    assert total_damage == damage_per_hit * hits
    after = bodies(engine.step(index))
    assert after[resting] == before[resting]
    assert before[active][0] - after[active][0] == total_damage


def test_cassiopeia_preview_with_multiple_attack_targets(engine):
    obs = engine.reset_combat(fixture_spec(["CASSIOPEIA"] * 20, encounter="SLIMES_WEAK"))
    assert sum(kind == TokenKind.CREATURE and zone == Zone.ENEMY and f[4] > 0
               for (kind, _, zone, *_), f in zip(obs.tok_ints, obs.tok_feats)) == 3
    index = indices(obs, ActionKind.PLAY_CARD, "CASSIOPEIA")[0]
    damage_per_hit, hits, total_damage, kills = obs.cand_feats[index, 4:8]
    assert damage_per_hit > 0
    assert hits == hand_size(obs) - 1
    assert total_damage == pytest.approx(damage_per_hit * hits)
    assert kills == 0

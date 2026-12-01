import pytest

from sts2env.protocol import ActionKind as A, DecisionKind
from test_forestcraft import choose, engine, fixture_spec, indices


@pytest.mark.parametrize("spend_last_energy", [False, True])
def test_jewel_dress_up_offers_only_affordable_exhaust_selections(engine, spend_last_energy):
    blitz = {"id": "SHADOWVERSEBYDMOD_CARD_BLITZ", "upgrades": 1}
    obs = engine.reset_combat(fixture_spec([blitz, blitz, "JEWEL_DRESS_UP", "FOREST_DEFENSE"],
                                          encounter="CEREMONIAL_BEAST_BOSS"))
    for _ in range(2):
        obs = choose(engine, obs, A.PLAY_CARD, "BLITZ")
    if spend_last_energy:
        obs = choose(engine, obs, A.PLAY_CARD, "FOREST_DEFENSE")
    choice = choose(engine, obs, A.PLAY_CARD, "JEWEL_DRESS_UP")
    assert choice.decision == DecisionKind.CARD_SELECT
    if not spend_last_energy:
        assert len(indices(choice, A.SELECT_CARD, "BLITZ")) == 2
        choice = choose(engine, choice, A.SELECT_CARD, "BLITZ")
    assert choice.cand_ints[:, 0].tolist() == [A.CONFIRM_SELECTION]
    after = choose(engine, choice, A.CONFIRM_SELECTION)
    assert after.decision == DecisionKind.COMBAT
    assert len(indices(after, A.PLAY_CARD, "BLITZ")) == int(not spend_last_energy)

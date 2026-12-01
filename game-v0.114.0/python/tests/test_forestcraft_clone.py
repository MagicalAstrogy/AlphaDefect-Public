import numpy as np

from sts2env import ActionKind, DecisionKind, Sts2Env
from sts2rl.archetypes import FORESTCRAFT_ID, FORESTCRAFT_INITIAL_4


def test_clone_at_suspended_component_hook():
    spec = dict(character=FORESTCRAFT_ID, seed="ALFHEIMR", ascension=0, act=0, encounter="weak",
                archetypes=FORESTCRAFT_INITIAL_4,
                deck=[{"id": "SHADOWVERSEBYDMOD_CARD_" + card} for card in ("ALFHEIMR", "FOREST_ATTACK", "FOREST_DEFENSE")])
    with Sts2Env(labels=True) as env:
        def open_choice():
            hand = env.reset_combat(spec)
            action = next(i for i, text in enumerate(hand.labels)
                          if hand.cand_ints[i, 0] == ActionKind.PLAY_CARD and "ALFHEIMR" in text)
            choice = env.step(action)
            assert choice.decision == DecisionKind.CARD_SELECT and choice.num_actions == 3

        reference = []
        for action in range(3):
            open_choice()
            result = env.step(action)
            assert result.decision == DecisionKind.COMBAT
            reference.append(result)

        open_choice()
        env.snapshot(0)
        for action in (0, 1, 2, 1, 0):
            env.restore(0)
            result = env.step(action)
            for name in ("header", "tok_ints", "tok_feats", "tok_priv", "cand_ints", "cand_feats"):
                np.testing.assert_array_equal(getattr(result, name), getattr(reference[action], name))
            assert result.labels == reference[action].labels

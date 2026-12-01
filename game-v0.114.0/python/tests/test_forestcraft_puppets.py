import pytest

from sts2env import ActionKind, DecisionKind, Sts2Env
from sts2rl.archetypes import FORESTCRAFT_ID, FORESTCRAFT_INITIAL_4


@pytest.mark.parametrize("revive", ["SYNCHRONOUS_HEARTS", "ZWEI_SYMPHONIC_HEART"])
def test_victoria_death_and_revival(revive):
    cards = ["SYNCHRONOUS_HEARTS", "RETURNING_SLASH", revive]
    spec = dict(character=FORESTCRAFT_ID, archetypes=FORESTCRAFT_INITIAL_4, seed="VICTORIA-REVIVE",
                ascension=0, act=0, encounter="THE_KIN_BOSS", relics=["LANTERN"], potions=["ENERGY_POTION"],
                deck=[{"id": "SHADOWVERSEBYDMOD_CARD_" + card} for card in cards])

    def find(obs, kind, *parts):
        return next(i for i, label in enumerate(obs.labels) if obs.cand_ints[i, 0] == kind
                    and all(part in label for part in parts))

    with Sts2Env(labels=True) as env:
        obs = env.reset_combat(spec)
        obs = env.step(find(obs, ActionKind.PLAY_CARD, "SYNCHRONOUS_HEARTS"))
        hit = find(obs, ActionKind.PLAY_CARD, "RETURNING_SLASH", "VICTORIA")
        target = obs.cand_ints[hit, 2]
        model = obs.tok_ints[target, 1]
        assert obs.tok_feats[target, 0] == 1

        obs = env.step(hit)
        assert obs.decision == DecisionKind.COMBAT
        assert any("GILDED_BLADE" in label for label in obs.labels)
        assert not any(tok[1] == model and feat[3] for tok, feat in zip(obs.tok_ints, obs.tok_feats))

        obs = env.step(find(obs, ActionKind.USE_POTION, "ENERGY"))
        obs = env.step(find(obs, ActionKind.PLAY_CARD, revive))
        assert obs.decision == DecisionKind.COMBAT
        alive = [i for i, (tok, feat) in enumerate(zip(obs.tok_ints, obs.tok_feats))
                 if tok[1] == model and feat[3] and feat[0] > 0]
        assert len(alive) == 1
        assert any(c[0] == ActionKind.RIGHT_CLICK_POWER and c[1] == alive[0] for c in obs.cand_ints)

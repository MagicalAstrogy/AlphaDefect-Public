from types import SimpleNamespace

import numpy as np

from sim_pimc import ActionKind, TokenKind, Zone, cand_keys, enemy_left


def test_search_distinguishes_allied_targets_and_power_instances():
    tokens = np.array([[TokenKind.CREATURE, 9, Zone.ALLY, -1, 1],
                       [TokenKind.CREATURE, 9, Zone.ALLY, -1, 2],
                       [TokenKind.CREATURE, 8, Zone.ENEMY, -1, 3]])
    features = np.zeros((3, 30))
    features[:, 0] = (6, 6, 10)
    features[:, 1] = (6, 6, 20)
    features[:, 3] = 1
    actions = np.array([[ActionKind.PLAY_CARD, -1, 0, 100, 0],
                        [ActionKind.PLAY_CARD, -1, 1, 100, 0],
                        [ActionKind.RIGHT_CLICK_POWER, 0, 2, 50, 0],
                        [ActionKind.RIGHT_CLICK_POWER, 0, 2, 50, 0],
                        [ActionKind.RIGHT_CLICK_POWER, 1, 2, 50, 0]])
    power = np.zeros((5, 3))
    power[2:] = [(1, 0, 3), (1, 1, 3), (1, 0, 4)]
    obs = SimpleNamespace(header=[30], tok_ints=tokens, tok_feats=features, cand_ints=actions, cand_feats=power)
    assert enemy_left(obs) == 0.5
    for loose in (False, True):
        # Tree search removes the occurrence suffix before merging actions.
        keys = [key[:-1] for key in cand_keys(obs, loose)]
        assert len(set(keys)) == len(actions)

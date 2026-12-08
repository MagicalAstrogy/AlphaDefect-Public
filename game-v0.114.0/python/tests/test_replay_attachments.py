from types import SimpleNamespace

import numpy as np

from sts2env.protocol import TokenKind, Zone
from sts2rl.replay import describe


def test_card_attachment_order_matches_tokens_and_preserves_power_features():
    tokens = np.array([
        [TokenKind.GLOBAL, 0, Zone.NONE, -1, 0],
        [TokenKind.CARD, 11, Zone.DECK, 0, 3],
        [TokenKind.SELECTED_CARD, 12, Zone.OFFER, 0, 0],
        [TokenKind.POWER, 22, Zone.NONE, 2, 0],
        [TokenKind.POWER, 21, Zone.NONE, 1, 0],
        [TokenKind.POWER, 24, Zone.NONE, -1, 0],
        [TokenKind.POWER, 25, Zone.NONE, 10, 0],
        [TokenKind.POWER, 23, Zone.NONE, 2, 0],
    ], dtype=np.int32)
    features = np.zeros((len(tokens), 20), np.float32)
    features[1, 3], features[2, 3] = 2, 1
    for i in (3, 4, 7):
        features[i, :7] = np.arange(i, i + 7)
    frame = SimpleNamespace(tok_ints=tokens, tok_feats=features, header=[30, 5],
                            cand_ints=np.array([[1, -1, -1, 0, 0]]),
                            cand_feats=np.zeros((1, 3)), num_actions=1)
    row = describe(frame, 0, np.ones(1))
    assert row['cx'] == [[Zone.DECK, 11, 2, 3, 0, 21, 4], [Zone.OFFER, 12, 1, 0, 0, 22, 3]]
    assert row['cxa'] == [
        [Zone.DECK, 11, 2, [[21, 4, 5, 6, 7, 8, 9, 10]]],
        [Zone.OFFER, 12, 1, [[22, 3, 4, 5, 6, 7, 8, 9], [23, 7, 8, 9, 10, 11, 12, 13]]],
    ]

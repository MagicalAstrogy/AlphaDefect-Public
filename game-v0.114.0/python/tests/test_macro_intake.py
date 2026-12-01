from types import SimpleNamespace

import numpy as np

from sts2rl.features import Ragged
from sts2rl.train import deferred_macro_intake, macro_cut_intake, macro_defer


def segment(first, acts, versions, **extra):
    n = len(acts)
    header = np.zeros((n, 16), dtype=np.int32)
    header[:, 6] = acts
    header[:, 13] = np.arange(first, first + n)
    entities = np.zeros((n, 5), dtype=np.int32)
    features = np.zeros((n, 4), dtype=np.float32)
    offsets = np.arange(n + 1)
    ragged = Ragged(header, entities, features, features[:, :2], offsets, entities, features, offsets)
    return dict(gid="game", ragged=ragged, len=n, macro=np.ones(n, bool), fresh=np.ones(n, bool),
                actions=np.arange(first, first + n), logp=np.zeros(n), values=np.arange(first, first + n) * 0.1,
                rewards=np.ones(n), vers=np.asarray(versions), **extra)


def test_terminal_macro_intake_counts_selected_rows_and_incomplete_games():
    cfg = SimpleNamespace(macro_lam=0.95, macro_seg_adv=False, macro_defer_lag=2)
    pending = {}
    assert macro_defer(segment(0, [0, 0], [5, 6], segment=True), pending, 7, cfg) is None
    win = macro_defer(segment(2, [1, 2], [9, 10], win=True, run_len=4), pending, 10, cfg)
    partial = macro_defer(segment(4, [2], [10], win=True, run_len=5), pending, 10, cfg)
    mid = macro_defer(segment(0, [1], [10], start_act=1, run_len=1), pending, 10, cfg)
    assert not pending
    assert win["fresh"].tolist() == [False, False, True, True]
    # Two ordinary combat rows precede the deferred rows in this batch.
    trajs = [{"len": 2}, win, partial, mid]
    counts = deferred_macro_intake(trajs, np.array([0, 1, 4, 5, 6, 7]))
    assert counts["win"] == [[2, 0, 1, 1], [1, 1, 1, 0], [1, 1, 1, 0]]
    assert counts["partial"][2] == [1, 1, 1, 0]
    assert counts["mid_loss"][1] == [1, 1, 1, 0]


def test_cut_keeps_the_forced_action_for_its_own_future_and_accounts_at_commit():
    def parts():
        return [segment(0, [0, 0], [3, 4], segment=True),
                segment(2, [0, 1, 1], [5, 6, 7], segment=True, forced=np.array([0, 1, 0], bool)),
                segment(5, [2], [9], segment=True, forced=np.array([True])),
                segment(6, [2], [12], win=True, run_len=7)]

    cfg = SimpleNamespace(macro_lam=0.95, macro_seg_adv=False, macro_defer_lag=4, run_group=1)
    clock = [5, 7, 9, 12]
    pending = {}
    baseline = [macro_defer(item, pending, v, cfg) for item, v in zip(parts(), clock)]
    assert baseline[:3] == [None, None, None] and not pending
    cfg.macro_release_at_cut = True
    first, early, later, terminal = [macro_defer(item, pending, v, cfg) for item, v in zip(parts(), clock)]
    assert first is None and not pending
    assert early["actions"].tolist() == [0, 1, 2]
    assert later["actions"].tolist() == [3, 4]
    assert terminal["actions"].tolist() == [5, 6] and terminal["macro_outcome"] == "win"
    for key in ("actions", "adv", "ret", "forced", "vers"):
        np.testing.assert_array_equal(np.concatenate([p[key] for p in [early, later, terminal]]), baseline[-1][key])
    # The first optimizer batch selects two of its three prefix rows.
    assert macro_cut_intake([early], np.array([0, 2]), 7, 4) == {}
    ordinary = {"len": 2}
    assert macro_cut_intake([ordinary, later], np.array([0, 2, 3]), 9, 4) == {}
    result = macro_cut_intake([terminal], np.array([0, 1]), 12, 4)
    assert result["win"] == [[3, 2, 0, 1, 0, 1], [2, 2, 0, 1, 0, 1], [2, 2, 2, 1, 0, 0]]


def test_group_and_interrupted_games_keep_terminal_release():
    cfg = SimpleNamespace(macro_lam=0.95, macro_seg_adv=False, macro_defer_lag=4,
                          macro_release_at_cut=True, run_group=2)
    pending = {}
    assert macro_defer(segment(0, [0, 1], [1, 1], segment=True, forced=np.array([False, True])), pending, 1, cfg) is None
    final = macro_defer(segment(2, [1], [1], run_len=3), pending, 1, cfg)
    assert "cut_receipt" not in final and final["len"] == 3
    cfg.run_group = 1
    assert macro_defer(segment(5, [0, 1], [1, 1], segment=True, forced=np.array([False, True])), pending, 1, cfg) is None
    final = macro_defer(segment(7, [1], [1], run_len=8), pending, 1, cfg)
    assert final["macro_outcome"] == "partial" and final["len"] == 3

from types import SimpleNamespace

import numpy as np

from sts2rl.features import Ragged
from sts2rl.train import deferred_macro_intake, gae_macro, macro_cut_intake, macro_defer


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


def test_lossy_remote_macro_drops_only_interrupted_chain():
    cfg = SimpleNamespace(macro_lam=.95, macro_seg_adv=False, macro_defer_lag=6)
    pending = {}
    first = segment(0, [0, 0], [8, 8], segment=True, lossy_transport=True)
    assert macro_defer(first, pending, 9, cfg) is None
    final = segment(4, [0], [9], run_len=5, lossy_transport=True)
    assert macro_defer(final, pending, 9, cfg) is None
    assert final["gap_macro_rows"] == 3 and not pending
    assert not first["fresh"].any() and not final["fresh"].any()
    complete = segment(0, [0, 0], [9, 9], run_len=2, lossy_transport=True)
    assert macro_defer(complete, pending, 9, cfg)["len"] == 2


def test_choice_trace_collapses_singletons_and_keeps_combat_rewards():
    # The forced continuation has a deliberately poor value estimate. It must
    # cancel when propagating back to the preceding actual choice.
    values = np.array([0.2, 9.0, -7.0, 0.4])
    rewards = np.array([0.0, 0.1, 0.2, 1.0])
    macro = np.array([True, False, True, True])
    adv = np.zeros(4)
    ret = np.zeros(4)
    offsets = np.array([0, 2, 6, 7, 10])
    gae_macro(values, rewards, macro, 0.5, adv, ret, boot=0.2, cand_off=offsets)
    np.testing.assert_allclose(ret, [1.1, 0, 1.0, 1.2])
    np.testing.assert_allclose(adv, [0.9, 0, 8.0, 0.8])
    gae_macro(values, rewards, macro, 0.5, adv, ret, cut=np.array([0, 0, 0, 1]), cand_off=offsets)
    np.testing.assert_allclose(ret, [0.7, 0, 0.6, 1.0])
    gae_macro(values, rewards, macro, 0.5, adv, ret, boot=0.2)
    np.testing.assert_allclose(ret, [-2.9, 0, 1.0, 1.2])


def test_choice_trace_crosses_segments_and_respects_exploration_cuts():
    cfg = SimpleNamespace(macro_lam=0.5, macro_seg_adv=False, macro_defer_lag=6,
                          macro_release_at_cut=True, macro_choice_trace=True, run_group=1)
    pending = {}
    first = segment(0, [0, 0], [1, 1], segment=True)
    assert macro_defer(first, pending, 2, cfg) is None
    middle = segment(2, [1, 1], [2, 2], segment=True, forced=np.array([False, True]))
    prefix = macro_defer(middle, pending, 2, cfg)
    np.testing.assert_allclose(prefix["ret"], [3.3, 2.3, 1.3])
    final = macro_defer(segment(4, [2], [3], run_len=5, win=True), pending, 3, cfg)
    np.testing.assert_allclose(final["ret"], [2, 1])
    assert not pending


def test_macro_choice_trace_boolean_override():
    from sts2rl.config import TrainConfig
    assert not TrainConfig().macro_choice_trace
    assert TrainConfig.from_args(["--macro-choice-trace"]).macro_choice_trace
    assert not TrainConfig.from_args(["--no-macro-choice-trace"]).macro_choice_trace

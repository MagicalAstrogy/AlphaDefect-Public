import numpy as np
import pytest

from sts2rl.actor import milestone_scale
from sts2rl.bridge import trajectory_revision
from sts2rl.config import TrainConfig
from sts2rl.train import normalize_policy_advantages


def samples():
    rng = np.random.default_rng(296)
    adv = rng.normal(size=384).astype(np.float32)
    i = np.arange(len(adv))
    macro, run = i < 110, i < 250
    adv[~run] = 2 + 30 * adv[~run]
    return adv, i % 12 != 0, macro, macro & (i % 17 == 2), ~macro & (i % 11 == 1), run


def test_combat_scales_are_independent_and_macro_is_unchanged():
    a, fresh, macro, legacy, det, run = samples()
    split = normalize_policy_advantages(a, fresh, macro, legacy, det, run_rows=run)
    pooled = normalize_policy_advantages(a, fresh, macro, legacy, det)
    rewritten = a.copy()
    rewritten[~run] *= 20
    again = normalize_policy_advantages(rewritten, fresh, macro, legacy, det, run_rows=run)
    np.testing.assert_array_equal(split[run], again[run])
    np.testing.assert_array_equal(split[macro], pooled[macro])
    assert not split[~fresh | legacy | det].any()
    for active in (macro & ~legacy, run & ~macro & ~det, ~run & ~det):
        values = split[active & fresh]
        assert values.mean() == pytest.approx(0, abs=1e-6)
        assert values.std() == pytest.approx(1, abs=1e-6)


def test_legacy_behavior_and_small_combat_fallback():
    a, fresh, macro, legacy, det, run = samples()
    expected = np.zeros_like(a)
    for m in (fresh & macro & ~legacy, fresh & ~macro & ~det):
        expected[m] = (a[m] - a[m].mean()) / (a[m].std() + 1e-8)
    for mask in (None, np.ones_like(run), np.arange(len(a)) < len(a) - 63):
        result = normalize_policy_advantages(a, fresh, macro, legacy, det, run_rows=mask)
        np.testing.assert_array_equal(result, expected)
    constant = np.ones_like(a)
    assert not normalize_policy_advantages(constant, fresh, macro, legacy, det, run_rows=run).any()


def test_milestone_schedule_and_collection_handshake(monkeypatch, tmp_path):
    engine = tmp_path / "engine"
    engine.write_bytes(b"same native executable")
    monkeypatch.setattr("sts2env.env.DEFAULT_DLL", engine)
    monkeypatch.setenv("STS2_GAME_DIR", str(tmp_path))
    cfg = TrainConfig()
    original = trajectory_revision(cfg)
    cfg.downfall_split_combat_adv = True
    assert trajectory_revision(cfg) == original
    cfg.milestone_from = 200
    cfg.milestone_ramp = 400
    timed = trajectory_revision(cfg)
    assert timed != original
    assert [milestone_scale(cfg, v) for v in (190, 200, 400, 600, 850)] == [1, 1, .5, 0, 0]
    cfg.milestone_ramp += 1
    assert trajectory_revision(cfg) != timed
    cfg.milestone_from = None
    assert trajectory_revision(cfg) == original
    cfg.fixed_boss_hands = not cfg.fixed_boss_hands
    assert trajectory_revision(cfg) != original


def test_split_is_opt_in_and_has_a_boolean_override():
    assert not TrainConfig().downfall_split_combat_adv
    assert TrainConfig.from_args(["--downfall-split-combat-adv"]).downfall_split_combat_adv
    assert not TrainConfig.from_args(["--no-downfall-split-combat-adv"]).downfall_split_combat_adv

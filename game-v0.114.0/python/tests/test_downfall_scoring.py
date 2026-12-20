from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from sts2env.protocol import TokenKind
from sts2rl.actor import deck_potential, hp_potential, settle_run_boss
from sts2rl.config import TrainConfig


def scoring():
    return TrainConfig(run_hp_shaping=.003, deck_size_limit=27, deck_over_coef=.002,
                       act3_boss_reward=.5, boss_end_hp_penalty=.003)


def test_forestcraft_deck_size_reward_is_disabled():
    config_path = Path(__file__).resolve().parents[2] / "tools/colab/forestcraft_downfall_config.json"
    for args in (["--character", "FORESTCRAFT"], ["--config", str(config_path)]):
        assert TrainConfig.from_args(args).deck_over_coef == 0.0


def test_deck_potential_charges_only_net_cards_above_27(monkeypatch):
    monkeypatch.setattr("sts2rl.actor.rare_mask", lambda: np.zeros(1, dtype=bool))
    cfg = scoring()
    obs = SimpleNamespace(floor=1, tok_ints=np.array([[TokenKind.GLOBAL, 0, 0]]),
                          tok_feats=np.zeros((1, 20)))
    for floor in (1, 52):
        obs.floor = floor
        scores = []
        for size in (26, 27, 28, 30, 30, 27):
            obs.tok_feats[0, 12] = size
            scores.append(deck_potential(cfg, obs))
        assert scores == pytest.approx([0, 0, -.002, -.006, -.006, 0])
        assert np.diff(scores) == pytest.approx([0, -.002, -.004, 0, .006])


def test_health_potential_keeps_curve_at_one_tenth_strength():
    ref = TrainConfig(run_hp_shaping=.03)
    for hp in (0, 6, 35, 70):
        assert hp_potential(scoring(), hp, 70, 65) == pytest.approx(hp_potential(ref, hp, 70, 65) / 10)


def run_state():
    return SimpleNamespace(cb_key="", rewards=[0.0], bosses=[], boss_route=[["A"], ["B"], ["C","D"]],
                           fought_bosses=[], ms_full=0.0, version=100, probe=None, choices=Counter())


@pytest.mark.parametrize("hp,expected", [(0,0), (29,0), (30,0), (35,-.0015), (40,-.003), (70,-.012), (100,-.021)])
def test_boss_end_hp(hp, expected):
    t = run_state()
    t.cb_key = "0:Boss:A"
    settle_run_boss(scoring(), t, SimpleNamespace(hp=hp, max_hp=100, done=hp == 0, victory=False))
    assert t.rewards[-1] == pytest.approx(expected)


@pytest.mark.parametrize("scheduled", [True, False])
def test_act_three_first_win_and_final_boss(scheduled):
    t = run_state()
    if not scheduled:
        t.boss_route = None
    t.probe = {"selected": True, "reward_events": []}
    cfg = scoring()
    for act, enc, won, expected in [(0,"A",True,-.006), (1,"B",True,-.006),
                                    (2,"C",True,.5), (2,"D",True,-.006)]:
        t.fought_bosses.append(enc)
        t.cb_key = f"{act}:Boss:{enc}"
        t.rewards.append(0.0)
        settle_run_boss(cfg, t, SimpleNamespace(hp=40, max_hp=80, done=enc=="D", victory=enc=="D" and won))
        assert t.rewards[-1] == pytest.approx(expected)
    assert [step for step, name, _ in t.probe["reward_events"] if name == "boss_end_hp"] == [1, 2, 4]
    assert t.ms_full == .5
    t = run_state()
    t.fought_bosses = ["A","B","C"]
    t.cb_key = "2:Boss:C"
    settle_run_boss(cfg, t, SimpleNamespace(hp=0, max_hp=80, done=True, victory=False))
    assert t.rewards == [0.0]


def test_unscheduled_act_three_encounter_still_charges_hp():
    t = run_state()
    t.fought_bosses = ["A", "B"]
    t.cb_key = "2:Boss:other"
    settle_run_boss(scoring(), t, SimpleNamespace(hp=50, max_hp=100, done=False, victory=False))
    assert t.rewards == pytest.approx([-.006])

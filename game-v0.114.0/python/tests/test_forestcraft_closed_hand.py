import json
from pathlib import Path

import pytest

from sts2env import ActionKind as A, DecisionKind as D, Sts2Env


@pytest.fixture(scope="module")
def cases():
    return json.loads((Path(__file__).parent / "fixtures/forestcraft_tree_of_wonders.json").read_text())


def test_tree_of_wonders_continues_the_native_double_boss(cases):
    case = cases["chain"]
    with Sts2Env() as env:
        obs = env.reset_combat(case["spec"])
        for action in case["actions"][:-1]:
            obs = env.step(action)
        ending = case["actions"][-1]
        assert obs.hp == 89 and obs.cand_ints[ending, 0] == A.END_TURN
        wins, bosses = obs.combats_won, tuple(obs.header[16:18])
        obs = env.step(ending)
        assert obs.decision == D.COMBAT and obs.in_combat and obs.hp == 73
        assert obs.combats_won == wins + 1 and obs.header[23] == 1 and tuple(obs.header[16:18]) == bosses
        for _ in range(10):
            if obs.done or obs.stuck:
                break
            action = next((i for i, row in enumerate(obs.cand_ints) if row[0] in (A.END_TURN, A.CONFIRM_SELECTION)), 0)
            obs = env.step(action)
        assert obs.done and not obs.stuck and not obs.victory and obs.hp == 0 and obs.header[23] == 1


def test_tree_of_wonders_preserves_the_full_run_rewards(cases):
    case = cases["run"]
    with Sts2Env() as env:
        obs = env.reset_run(**case["reset"], replay=case["actions"][:-1])
        ending = case["actions"][-1]
        assert obs.hp == 41 and obs.floor == 13 and obs.cand_ints[ending, 0] == A.END_TURN
        wins = obs.combats_won
        obs = env.step(ending)
        assert obs.decision == D.REWARDS and obs.hp == 15 and obs.combats_won == wins + 1
        assert A.TAKE_REWARD in obs.cand_ints[:, 0]
        obs = env.step(next(i for i, row in enumerate(obs.cand_ints) if row[0] == A.LEAVE))
        assert obs.decision == D.MAP
        obs = env.step(next(i for i, row in enumerate(obs.cand_ints) if row[0] == A.MAP_MOVE))
        assert obs.decision == D.SHOP and obs.floor == 14 and not obs.done

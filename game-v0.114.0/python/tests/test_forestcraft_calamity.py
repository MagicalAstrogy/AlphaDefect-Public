import json
from pathlib import Path

from sts2env import ActionKind as A, DecisionKind as D, Sts2Env


def test_calamity_after_combat_preserves_native_rewards_and_map():
    fixture = Path(__file__).with_name("fixtures") / "forestcraft_calamity_rewards.json"
    case = json.loads(fixture.read_text())
    reset = {key: value for key, value in case["reset"].items() if key not in ("mode", "op")}
    with Sts2Env(labels=True) as env:
        obs = env.reset_run(**reset, replay=case["actions"][:-1])
        ending = case["actions"][-1]
        assert obs.floor == 15 and obs.hp == 9 and obs.cand_ints[ending, 0] == A.PLAY_CARD
        wins = obs.combats_won
        obs = env.step(ending)
        assert obs.combats_won == wins + 1 and obs.hp == 8 and obs.decision == D.REWARDS
        for kind, label, next_decision in (
            (A.TAKE_REWARD, "卡牌奖励", D.CARD_REWARD),
            (A.PICK_CARD_REWARD, "BATTLEDORE_WOODSMAIDEN", D.REWARDS),
            (A.LEAVE, "", D.MAP),
            (A.MAP_MOVE, "RestSite", D.REST_SITE),
        ):
            matches = [i for i, candidate in enumerate(obs.cand_ints)
                       if candidate[0] == kind and label in obs.labels[i]]
            assert matches, obs.labels
            obs = env.step(matches[0])
            assert obs.decision == next_decision and not obs.stuck and not obs.done
        assert obs.floor == 16 and obs.combats_won == wins + 1

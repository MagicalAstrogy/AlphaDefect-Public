from fixtures.forestcraft_nested_resolution import BOMB_ACTIONS, BOMB_SEED, HOPPER_ACTIONS, HOPPER_SEED
from sts2env import ActionKind, DecisionKind, Sts2Env
from sts2env.protocol import TokenKind, Zone


def replay_to_reward(env, seed, actions, floor, hp, action_label):
    obs = env.reset_run(
        "SHADOWVERSEBYDMOD_CHARACTER_FORESTCRAFT_CHARACTER", 10, seed,
        snapshots=True, route_summary=True, loop_cut=True, stall_turns=12,
        archetypes=["combo", "fairy", "evolution", "unkilling"],
        downfall_run=True, shadowverse_bosses=True, replay=actions[:-1],
    )
    assert obs.in_combat and obs.floor == floor
    assert action_label in obs.labels[actions[-1]]
    reward = env.step(actions[-1])
    assert reward.decision == DecisionKind.REWARDS and reward.hp == hp
    assert reward.combats_won == obs.combats_won + 1 and not reward.in_combat
    return reward


def test_hopper_killed_inside_unkilling_returns_the_stolen_card_once():
    with Sts2Env(labels=True) as env:
        reward = replay_to_reward(env, HOPPER_SEED, HOPPER_ACTIONS, 19, 24, "结束回合")
        take, = [i for i, name in enumerate(reward.labels) if "SpecialCardReward" in name]
        vocab = env.vocab()

        def returned_copies(obs):
            return sum(t[0] == TokenKind.CARD and t[2] == Zone.DECK and
                       vocab[t[1]].endswith("CARD_MICHELLE_KIND_MINDREADER") for t in obs.tok_ints)

        assert returned_copies(reward) == 0
        after = env.step(take)
        assert after.decision == DecisionKind.REWARDS and returned_copies(after) == 1
        assert all("SpecialCardReward" not in name for name in after.labels)


def test_bomb_triggered_after_rune_earth_dies_reaches_the_map():
    with Sts2Env(labels=True) as env:
        reward = replay_to_reward(env, BOMB_SEED, BOMB_ACTIONS, 33, 18, "THE_BOMB")
        leave, = [i for i, row in enumerate(reward.cand_ints) if row[0] == ActionKind.LEAVE]
        after = env.step(leave)
        assert after.decision == DecisionKind.MAP and not after.done

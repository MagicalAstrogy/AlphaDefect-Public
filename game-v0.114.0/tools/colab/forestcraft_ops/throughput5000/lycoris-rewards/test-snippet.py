def test_lycoris_victory_releases_first_boss_rewards(engine):
    case = json.loads((Path(__file__).parent / "fixtures/forestcraft_lycoris_boss.json").read_text())
    obs = engine.reset_run(FORESTCRAFT_ID, 10, case["seed"], snapshots=True, route_summary=True,
                           loop_cut=True, stall_turns=25, archetypes=FOCUS, replay=case["actions"][:-1])
    action = case["actions"][-1]
    assert obs.act == 0 and obs.floor == 17 and obs.cand_ints[action, 0] == A.END_TURN
    wins = obs.combats_won
    obs = engine.step(action)
    assert obs.combats_won == wins + 1 and obs.decision == DecisionKind.REWARDS and not obs.done
    obs = choose(engine, obs, A.TAKE_REWARD, "卡牌奖励")
    assert obs.decision == DecisionKind.CARD_REWARD
    obs = choose(engine, obs, A.PICK_CARD_REWARD)
    assert obs.decision == DecisionKind.REWARDS
    obs = choose(engine, obs, A.LEAVE)
    assert obs.act == 1 and obs.decision == DecisionKind.MAP and not obs.done



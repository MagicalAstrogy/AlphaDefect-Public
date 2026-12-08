from fixtures.forestcraft_fragrantwood_reward import exhaust_with_ashes, field_reward


def test_fragrantwood_exhaust_allows_the_won_rooms_rewards():
    field_reward()


def test_fragrantwood_creates_bounties_while_enemy_survives():
    exhaust_with_ashes(1)


def test_fragrantwood_exhaust_can_start_the_next_encounter():
    exhaust_with_ashes(2)

from fixtures.forestcraft_alberta_action import CASES, replay


def test_recursive_alberta_play_reaches_the_native_following_turns():
    replay(CASES[0])


def test_homecoming_monster_action_preserves_the_native_outcome():
    replay(CASES[1])


def test_recursive_alberta_with_strangle_continues():
    replay(CASES[2])


def test_recursive_alberta_with_rupture_continues():
    replay(CASES[3])

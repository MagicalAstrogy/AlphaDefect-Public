from fixtures.forestcraft_alberta_action import CASES, replay


def test_recursive_alberta_play_reaches_the_native_following_turns():
    replay(CASES[0])


def test_unfinished_monster_action_still_reports_the_actual_error():
    replay(CASES[1])


def test_recursive_alberta_with_strangle_continues():
    replay(CASES[2])


def test_recursive_alberta_with_rupture_continues():
    replay(CASES[3])

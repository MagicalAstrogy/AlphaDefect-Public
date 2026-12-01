from fixtures.forestcraft_boss_panel_states import mysterian, stun_cases
from test_forestcraft import engine


def test_both_mysterian_body_orders_preserve_one_live_boss_hand(engine):
    mysterian(engine, engine.vocab())


def test_native_whistle_stun_preserves_hand_and_exposes_aura_only_damage(engine):
    stun_cases(engine, engine.vocab())

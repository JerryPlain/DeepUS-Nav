from deepusnav.modes import get_mode


def test_debug_is_small_and_is_the_safe_default_preset():
    debug = get_mode("debug")
    full = get_mode("full")
    assert debug.patients.name == "patients"
    assert debug.states_per_patient < full.states_per_patient
    assert debug.actions_per_state >= 2


def test_modes_use_distinct_splits_and_outputs():
    debug = get_mode("debug")
    full = get_mode("full")
    assert debug.split != full.split
    assert debug.root != full.root

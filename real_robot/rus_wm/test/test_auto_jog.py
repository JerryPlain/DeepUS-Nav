"""The auto-jog decision: a pure function of the plan and the loop's state."""

import math

import pytest

from rus_wm.auto_jog import Decision, Limits, LoopState, decide, track_cost


NOW = 1000.0


def _result(dx=3.0, dy=-3.0, dz=0.0, expected_now=60.0, stamp=NOW - 0.5, **over):
    r = {
        "status": "ok",
        "stamp": stamp,
        "belief": {"expected_goal_distance_mm": expected_now},
        "plan": {"displacement_mm": [dx, dy, dz], "expected_goal_distance_now_mm": expected_now},
    }
    r.update(over)
    return r


def _armed(**over) -> LoopState:
    s = LoopState(armed=True, inference_status="running | ...")
    for k, v in over.items():
        setattr(s, k, v)
    return s


# ------------------------------------------------------------------ the happy path ----
def test_a_fresh_plan_becomes_one_jog_in_the_plane() -> None:
    d = decide(_result(), _armed(), Limits(max_step_mm=10.0), NOW)
    assert d.jog_mm == (3.0, -3.0, 0.0)
    assert d.disarm is False
    assert d.stamp == pytest.approx(NOW - 0.5)


def test_the_same_tick_is_never_acted_on_twice() -> None:
    state = _armed(last_acted_stamp=NOW - 0.5)
    d = decide(_result(stamp=NOW - 0.5), state, Limits(), NOW)
    assert d.jog_mm is None and "already acted" in d.reason


def test_a_newer_tick_is_acted_on() -> None:
    state = _armed(last_acted_stamp=NOW - 1.5)
    assert decide(_result(stamp=NOW - 0.5), state, Limits(), NOW).jog_mm is not None


# --------------------------------------------------------------------- the gates ----
def test_disarmed_does_nothing() -> None:
    d = decide(_result(), LoopState(armed=False), Limits(), NOW)
    assert d.jog_mm is None and d.reason == "disarmed"


def test_inference_must_be_running() -> None:
    d = decide(_result(), _armed(inference_status="ready (profile=atlas, atlas-only, cuda)"),
               Limits(), NOW)
    assert d.jog_mm is None and "not running" in d.reason and not d.disarm


def test_a_stale_plan_is_not_sent() -> None:
    d = decide(_result(stamp=NOW - 10.0), _armed(), Limits(plan_max_age_sec=2.5), NOW)
    assert d.jog_mm is None and "stale" in d.reason


def test_no_belief_means_no_jog() -> None:
    r = _result(belief={"status": "unavailable", "reason": "no live robot pose"})
    d = decide(r, _armed(), Limits(), NOW)
    assert d.jog_mm is None and "no belief" in d.reason and not d.disarm


def test_no_plan_means_no_jog() -> None:
    r = _result(); del r["plan"]
    d = decide(r, _armed(), Limits(), NOW)
    assert d.jog_mm is None and "no plan" in d.reason


def test_a_stay_proposal_sends_nothing() -> None:
    d = decide(_result(dx=0.0, dy=0.0), _armed(), Limits(), NOW)
    assert d.jog_mm is None and "stay" in d.reason and not d.disarm


# ------------------------------------------------------------ the things that disarm ----
def test_arrival_disarms_when_the_operator_asked_it_to() -> None:
    """Off by default now, to match the reference's run-to-timeout episode; see
    test_arrival_does_not_end_the_run_by_default."""
    d = decide(_result(expected_now=15.0), _armed(),
               Limits(stop_within_mm=20.0, terminate_on_success=True), NOW)
    assert d.jog_mm is None and d.disarm and "arrived" in d.reason


def test_a_depth_component_disarms_rather_than_being_clipped() -> None:
    """A non-zero Z means the calibrated basis is not loaded; pressing in automatically is
    the one motion this loop has no sensor for."""
    d = decide(_result(dz=-3.0), _armed(), Limits(max_depth_step_mm=0.0), NOW)
    assert d.jog_mm is None and d.disarm and "depth" in d.reason


def test_step_budget_disarms() -> None:
    d = decide(_result(), _armed(steps_sent=40), Limits(max_steps=40), NOW)
    assert d.jog_mm is None and d.disarm and "step budget" in d.reason


def test_travel_budget_disarms() -> None:
    d = decide(_result(), _armed(travel_mm=150.0), Limits(max_total_travel_mm=150.0), NOW)
    assert d.jog_mm is None and d.disarm and "travel budget" in d.reason


def test_consecutive_rejections_disarm() -> None:
    d = decide(_result(), _armed(consecutive_rejections=3), Limits(max_rejections=3), NOW)
    assert d.jog_mm is None and d.disarm and "rejected" in d.reason


def test_non_finite_plan_disarms() -> None:
    d = decide(_result(dx=math.nan), _armed(), Limits(), NOW)
    assert d.jog_mm is None and d.disarm


def test_budget_is_checked_before_the_plan_is_read() -> None:
    """A spent budget disarms even when the latest plan is unreadable garbage."""
    d = decide({"status": "ok"}, _armed(steps_sent=99), Limits(max_steps=40), NOW)
    assert d.disarm and "step budget" in d.reason


def test_decision_is_a_frozen_value() -> None:
    d = Decision(None, "x")
    with pytest.raises(Exception):
        d.reason = "y"  # type: ignore[misc]


# ------------------------------------------------------------------------- going slowly ----
def test_a_long_proposal_is_shortened_along_its_own_direction() -> None:
    """4.24 mm proposed, 1.5 mm sent, same heading: slower is about how much can go wrong
    before the next look, not about overriding the planner."""
    d = decide(_result(dx=3.0, dy=-3.0), _armed(), Limits(max_step_mm=1.5), NOW)
    assert d.jog_mm is not None
    x, y, z = d.jog_mm
    assert math.hypot(x, y) == pytest.approx(1.5)
    assert x / y == pytest.approx(3.0 / -3.0)
    assert z == 0.0


def test_a_short_proposal_is_sent_as_is() -> None:
    d = decide(_result(dx=0.6, dy=-0.8), _armed(), Limits(max_step_mm=1.5), NOW)
    assert d.jog_mm == pytest.approx((0.6, -0.8, 0.0))


def test_steps_are_spaced_by_the_minimum_interval() -> None:
    state = _armed(last_sent_at=NOW - 1.0)
    d = decide(_result(), state, Limits(min_interval_sec=3.0), NOW)
    assert d.jog_mm is None and "pausing" in d.reason and not d.disarm
    state.last_sent_at = NOW - 3.5
    assert decide(_result(), state, Limits(min_interval_sec=3.0), NOW).jog_mm is not None


# ----------------------------------------------------------------- live retuning ----
def test_limits_can_be_retuned_live_and_topics_cannot() -> None:
    """Speed is what an operator changes between arms; a restart for that is the same
    trap the inference node had, where `ros2 param set` reported success and did nothing."""
    import rclpy
    from rclpy.parameter import Parameter
    from rus_wm.auto_jog import AutoJog

    rclpy.init()
    try:
        node = AutoJog()
        try:
            r = node._on_set_parameters([Parameter("max_step_mm", value=4.0),
                                         Parameter("min_interval_sec", value=1.0)])
            assert r.successful
            assert node.limits.max_step_mm == 4.0 and node.limits.min_interval_sec == 1.0
            r = node._on_set_parameters([Parameter("max_step_mm", value=0.0)])
            assert not r.successful and "positive" in r.reason
            r = node._on_set_parameters([Parameter("jog_command_topic", value="/x")])
            assert not r.successful and "restart" in r.reason
        finally:
            node.destroy_node()
    finally:
        if rclpy.ok():
            rclpy.shutdown()


# -------------------------------------------------------------- going the wrong way ----
def _run(costs, limits=None) -> tuple[LoopState, Limits]:
    """Feed a series of per-tick costs through the trend tracker."""
    limits = limits or Limits()
    state = _armed()
    for c in costs:
        track_cost(state, c, limits)
    return state, limits


def test_a_sustained_rise_stops_the_loop() -> None:
    """A wrong calibration sign drives the probe away and the cost climbs and stays up."""
    trace = [60, 62, 58, 61, 59, 63, 60, 58, 62] + [60 + 8 * k for k in range(1, 26)]
    state, limits = _run(trace)
    assert state.rising_ticks >= limits.cost_rise_ticks, "a 200 mm climb has to read as a trend"
    d = decide(_result(expected_now=trace[-1]), state, limits, NOW)
    assert d.jog_mm is None and d.disarm
    assert "wrong way" in d.reason and "surface_cranio_caudal_mm" in d.reason


def test_the_first_real_run_is_not_read_as_a_wrong_direction() -> None:
    """The costs of run01 on 2026-09-21: down from 99 to 80 as the probe closed in, then
    a swing back to 96 that stopped the loop at step 8 under the old single-sample rule.
    The probe had moved the right way for 15 mm; only the belief's own noise had not."""
    trace = [99.05, 98.40, 99.35, 96.65, 94.47, 92.58, 87.28, 87.13, 86.31, 83.66,
             82.13, 80.82, 79.73, 82.11, 87.04, 88.21, 86.78, 84.86, 87.70, 93.39,
             96.76, 96.01]
    state, limits = _run(trace)
    assert not decide(_result(expected_now=trace[-1]), state, limits, NOW).disarm


def test_one_bad_sample_does_not_stop_the_loop() -> None:
    """A single spike is what the median is there to absorb."""
    state, limits = _run([60, 61, 59, 60, 140, 60, 61])
    assert state.rising_ticks == 0
    assert not decide(_result(expected_now=61.0), state, limits, NOW).disarm


def test_the_best_is_a_median_not_a_lucky_minimum() -> None:
    """A dip one tick deep must not become the bar the rest of the run is judged against."""
    state, _ = _run([90, 91, 89, 40, 90, 91, 90])
    assert state.best_cost_mm > 80.0


def test_an_empty_history_never_trips_the_check() -> None:
    """Before the first ticks of a run there is no trend to be against."""
    d = decide(_result(expected_now=500.0), _armed(), Limits(), NOW)
    assert not d.disarm and d.jog_mm is not None


def test_arrival_is_checked_before_the_rise() -> None:
    """Arriving after a detour reports arrival, not a wrong direction -- when arrival is
    what ends the run at all."""
    state, _ = _run([100, 101, 99, 100, 101])
    state.rising_ticks = 99
    d = decide(_result(expected_now=18.0), state,
               Limits(stop_within_mm=20.0, terminate_on_success=True), NOW)
    assert d.disarm and "arrived" in d.reason


def test_a_run_to_timeout_inside_the_tolerance_can_still_be_stopped_for_rising() -> None:
    """With arrival no longer ending the run, the other guards keep their say over the
    steps that follow it -- which is exactly the stretch retention@30mm scores."""
    state, _ = _run([100, 101, 99, 100, 101])
    state.rising_ticks = 99
    d = decide(_result(expected_now=18.0), state, Limits(stop_within_mm=20.0), NOW)
    assert d.disarm and "wrong way" in d.reason


# ------------------------------------------------------ the arm has to actually move ----
def test_an_arm_that_stops_following_stops_the_run() -> None:
    """2026-09-21: 47 steps into the edge of the workspace with the commanded 3.0 mm of X
    arriving as 0.66 mm, and nothing in the loop noticed."""
    state = _armed(unfollowed_jogs=3, last_execution_fraction=0.2)
    d = decide(_result(expected_now=90.0), state, Limits(max_unfollowed_jogs=3), NOW)
    assert d.jog_mm is None and d.disarm
    assert "not following" in d.reason and "20%" in d.reason


def test_one_short_step_is_not_enough_to_stop() -> None:
    """A controller catching up on one tick is ordinary."""
    state = _armed(unfollowed_jogs=1, last_execution_fraction=0.2)
    d = decide(_result(expected_now=90.0), state, Limits(max_unfollowed_jogs=3), NOW)
    assert not d.disarm and d.jog_mm is not None


def test_following_is_checked_before_the_cost_trend() -> None:
    """An arm that is not moving explains a flat cost; report the cause, not the symptom."""
    state = _armed(unfollowed_jogs=5, last_execution_fraction=0.1, rising_ticks=9)
    d = decide(_result(expected_now=90.0), state, Limits(), NOW)
    assert d.disarm and "not following" in d.reason


def test_run_20260921_1647_is_not_read_as_a_wrong_direction() -> None:
    """Its posterior jumped to another vertebra for three ticks -- 73 mm down to 32, then
    back to 85 -- and the five-tick median took 34 mm as the run's best, after which every
    later tick read as a 50 mm rise. The probe had been closing on L4 the whole time
    (72.3 mm of true error down to 59.1)."""
    trace = [87.5, 85.8, 90.4, 91.5, 80.9, 69.3, 80.4, 80.3, 78.7, 73.3, 33.7, 31.8,
             32.5, 42.2, 47.8, 44.5, 51.3, 47.5, 64.1, 79.2, 78.5, 66.7, 73.6, 84.8]
    state, limits = _run(trace)
    assert not decide(_result(expected_now=trace[-1]), state, limits, NOW).disarm
    assert state.best_cost_mm > 40.0, "a three-tick dip must not become the run's best"


def test_the_price_of_that_robustness_is_a_late_stop() -> None:
    """What a nine-tick median and a 60 mm threshold cost: an inverted calibration is
    caught only after the cost has climbed about 120 mm above the run's best, which at
    this rig's tracking gain is most of a travel budget. The budget, not this test, is
    what ends such a run in practice -- and `track_check.py` is what catches an inverted
    sign before a run rather than during one.
    """
    trace = [60, 62, 58, 61, 59, 63, 60, 58, 62] + [60 + 8 * k for k in range(1, 26)]
    limits, state, fired = Limits(), _armed(), -1
    for i, cost in enumerate(trace):
        track_cost(state, cost, limits)
        if fired < 0 and state.rising_ticks >= limits.cost_rise_ticks:
            fired = i
    assert fired > 0, "an inverted calibration must still be caught eventually"
    assert trace[fired] - state.best_cost_mm > 100.0
    assert trace[fired] - state.best_cost_mm < 150.0


# ---------------------------------------------------------------- the lateral axis ----
def test_lateral_gain_of_one_leaves_the_plan_alone() -> None:
    d = decide(_result(dx=3.0, dy=-3.0), _armed(), Limits(max_step_mm=9.0), NOW)
    assert d.jog_mm[0] == pytest.approx(3.0) and d.jog_mm[1] == pytest.approx(-3.0)


def test_lateral_gain_of_zero_keeps_the_probe_on_its_cranio_caudal_line() -> None:
    """Run 20260921_1655 started laterally aligned with L4 and drove 57 mm sideways while
    closing its cranio-caudal error from 59 mm to 2."""
    d = decide(_result(dx=3.0, dy=-3.0), _armed(), Limits(lateral_gain=0.0, max_step_mm=9.0), NOW)
    assert d.jog_mm[0] == 0.0
    assert d.jog_mm[1] == pytest.approx(-3.0)


def test_a_halved_lateral_still_moves_and_is_still_clipped_as_a_whole() -> None:
    d = decide(_result(dx=4.0, dy=-3.0), _armed(), Limits(lateral_gain=0.5, max_step_mm=2.0), NOW)
    assert math.hypot(*d.jog_mm[:2]) == pytest.approx(2.0)
    assert d.jog_mm[0] / d.jog_mm[1] == pytest.approx(2.0 / -3.0)


def test_a_purely_lateral_plan_with_the_axis_off_is_a_proposal_to_stay() -> None:
    d = decide(_result(dx=3.0, dy=0.0), _armed(), Limits(lateral_gain=0.0), NOW)
    assert d.jog_mm is None and "stay" in d.reason


# ------------------------------------------------ the probe stays near its own line ----
def test_arrival_does_not_end_the_run_by_default() -> None:
    """The reference runs every episode to its step budget: USNavEnv's
    terminate_on_success is False, and retention@30mm is defined on the steps after the
    first entry, so an episode that stopped on arrival could not be scored for it."""
    d = decide(_result(expected_now=5.0), _armed(), Limits(stop_within_mm=20.0), NOW)
    assert not d.disarm and d.jog_mm is not None


def test_arrival_ends_the_run_when_the_operator_asks_for_it() -> None:
    d = decide(_result(expected_now=5.0), _armed(),
               Limits(stop_within_mm=20.0, terminate_on_success=True), NOW)
    assert d.disarm and "arrived" in d.reason


def test_the_lateral_axis_is_held_at_the_excursion_limit_but_never_reversed() -> None:
    """Run 20260921_1655 was driven 57 mm off the line it started on, which on a lumbar
    phantom is off the spine. Outward is held; back is always allowed."""
    limits = Limits(max_lateral_excursion_mm=25.0, max_step_mm=9.0)
    out = decide(_result(dx=3.0, dy=-3.0), _armed(lateral_excursion_mm=26.0), limits, NOW)
    assert out.jog_mm[0] == 0.0, "further out must be held"
    assert out.jog_mm[1] == pytest.approx(-3.0), "the spine axis keeps moving"
    assert "lateral held" in out.reason and "+26 mm" in out.reason

    back = decide(_result(dx=-3.0, dy=-3.0), _armed(lateral_excursion_mm=26.0), limits, NOW)
    assert back.jog_mm[0] == pytest.approx(-3.0), "back toward the line is always allowed"
    assert "lateral held" not in back.reason


def test_the_same_holds_on_the_other_side() -> None:
    limits = Limits(max_lateral_excursion_mm=25.0, max_step_mm=9.0)
    assert decide(_result(dx=-3.0, dy=-3.0), _armed(lateral_excursion_mm=-30.0),
                  limits, NOW).jog_mm[0] == 0.0
    assert decide(_result(dx=3.0, dy=-3.0), _armed(lateral_excursion_mm=-30.0),
                  limits, NOW).jog_mm[0] == pytest.approx(3.0)


def test_inside_the_limit_the_lateral_axis_is_untouched() -> None:
    limits = Limits(max_lateral_excursion_mm=25.0, max_step_mm=9.0)
    d = decide(_result(dx=3.0, dy=-3.0), _armed(lateral_excursion_mm=10.0), limits, NOW)
    assert d.jog_mm[0] == pytest.approx(3.0) and "lateral held" not in d.reason


def test_a_zero_limit_disables_the_bound() -> None:
    d = decide(_result(dx=3.0, dy=-3.0), _armed(lateral_excursion_mm=500.0),
               Limits(max_lateral_excursion_mm=0.0, max_step_mm=9.0), NOW)
    assert d.jog_mm[0] == pytest.approx(3.0)


def test_run_20260921_1655_would_have_been_held_at_25_mm() -> None:
    """Replaying its own command pattern: twenty saturated X+ proposals from a start on
    the line. The bound turns 57 mm of drift into 25."""
    limits = Limits(max_lateral_excursion_mm=25.0, max_step_mm=4.5)
    excursion = 0.0
    for _ in range(20):
        d = decide(_result(dx=3.0, dy=-3.0), _armed(lateral_excursion_mm=excursion),
                   limits, NOW)
        excursion += d.jog_mm[0]                  # the arm followed X at 95 % that run
    assert 25.0 <= excursion <= 25.0 + 3.0


# ------------------------------------------------- a plan with no millimetre estimate ----
def _wm_result(dx=3.0, dy=-3.0, cost_after=0.71, stamp=NOW - 0.5) -> dict:
    """What the inference node publishes when the world model drives: a plan in base
    millimetres, a latent cost, and no belief distance -- that route has none."""
    return {"status": "ok", "stamp": stamp, "route": "world_model",
            "belief": {"status": "ok", "route": "world_model"},
            "plan": {"displacement_mm": [dx, dy, 0.0], "step_mm": math.hypot(dx, dy),
                     "d_alpha_rad": 0.0, "cost_now": 0.80, "cost_after": cost_after,
                     "cost_unit": "latent", "planner": {"planner": "cem"}}}


def test_a_world_model_plan_is_driven_without_a_millimetre_estimate() -> None:
    d = decide(_wm_result(), _armed(), Limits(max_step_mm=9.0), NOW)
    assert d.jog_mm is not None and not d.disarm
    assert d.jog_mm[0] == pytest.approx(3.0) and d.jog_mm[1] == pytest.approx(-3.0)
    assert "world model" in d.reason and "0.710" in d.reason


def test_without_millimetres_arrival_and_the_rise_test_are_skipped_not_tripped() -> None:
    """Both judge millimetres the route does not report; the budgets, the follow-through
    check and the adapter's refusals still end such a run."""
    state = _armed(rising_ticks=99)
    d = decide(_wm_result(), state, Limits(terminate_on_success=True, stop_within_mm=500.0), NOW)
    assert d.jog_mm is not None and not d.disarm


def test_a_world_model_plan_still_hits_the_budgets_and_the_follow_through_guard() -> None:
    d = decide(_wm_result(), _armed(steps_sent=60), Limits(max_steps=60), NOW)
    assert d.disarm and "step budget" in d.reason
    d = decide(_wm_result(), _armed(unfollowed_jogs=3, last_execution_fraction=0.1),
               Limits(max_unfollowed_jogs=3), NOW)
    assert d.disarm and "not following" in d.reason


def test_a_world_model_plan_with_a_broken_displacement_is_still_refused() -> None:
    d = decide(_wm_result(dx=math.nan), _armed(), Limits(), NOW)
    assert d.disarm and "non-finite" in d.reason

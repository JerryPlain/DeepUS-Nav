"""The wire from the planner's proposal to the jog adapter, with an arm switch.

Until this node existed the loop was closed by a person reading ``proposed move`` off the
console and pressing the matching jog button.  This does the same thing: it reads the plan
the inference node publishes with every Atlas result and sends **one** jog per inference
tick on the operator's own jog topic.  It publishes nothing else and it does not talk to
the controller -- the jog adapter does, and applies every guard it already applies to a
human's click: pose freshness, step limit, workspace box, command cooldown, and the
controller having to be subscribed.  Nothing here weakens those.

What it adds on top, because a machine will press the button faster and longer than a
person would:

* It is **disarmed at start** and only a ``SetBool`` service arms it.  Arming resets the
  budgets below; anything that trips a budget disarms it, and it says why.
* A budget of steps and of total travel, so a wrong sign runs the probe off the phantom
  by at most ``max_total_travel_mm`` rather than until someone notices.
* The depth axis is **never commanded**.  A proposal with a depth component means the
  surface calibration is not loaded (the calibrated basis puts the plan in the skin
  plane), and pressing the probe into anything automatically is the one motion this loop
  has no sensor for.  Such a plan disarms the loop rather than being clipped and sent.
* It stops on its own when the belief's expected distance to the target is inside the
  tolerance, which is what "arrived" means for this task.
* Consecutive rejections from the jog adapter disarm it: a rejected jog is a guard doing
  its job, and repeating the request is not the response.

The decision itself is a pure function of the plan and the loop's state so it can be
tested without ROS.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
import json
import math
import statistics
import time
from typing import Any

from geometry_msgs.msg import PoseStamped, Vector3Stamped
from rcl_interfaces.msg import SetParametersResult
import rclpy
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
from std_msgs.msg import String
from std_srvs.srv import SetBool


@dataclass
class LoopState:
    """Everything the decision depends on besides the plan itself."""

    armed: bool = False
    steps_sent: int = 0
    travel_mm: float = 0.0
    last_acted_stamp: float | None = None
    last_sent_at: float = -math.inf
    consecutive_rejections: int = 0
    inference_status: str = ""
    #: The last few expected distances, newest last. The belief's per-tick value swings
    #: several mm with the probe standing still, so the wrong-way test reads a median of
    #: this window rather than single samples -- on both sides of the comparison.
    recent_costs: list[float] = field(default_factory=list)
    #: The lowest *smoothed* cost seen since arming. Going back up past it is the loop's
    #: own evidence that it is driving the probe the wrong way.
    best_cost_mm: float = math.inf
    #: Consecutive ticks whose smoothed cost sits above that best by more than the margin.
    #: One tick is noise; a run of them is a trend.
    rising_ticks: int = 0
    #: The stamp of the last result folded into the trend. Arming acts on whatever result
    #: is in hand, which is one the previous tick already contributed; without this the
    #: same number would enter the window twice and shorten it.
    last_tracked_stamp: float | None = None
    #: The pose the run was armed at, and the probe's lateral displacement from it. The
    #: operator puts the probe on the spine before arming, so that pose is the line the
    #: run is meant to stay near; run 20260921_1655 left it by 57 mm and ended off the
    #: phantom's spine entirely.
    pose_at_arm_mm: tuple[float, float, float] | None = None
    lateral_excursion_mm: float = 0.0
    #: Where the probe was when the last jog went out, and what that jog asked for, so the
    #: next tick can see what the arm actually did with it.
    pose_at_last_jog_mm: tuple[float, float, float] | None = None
    last_jog_mm: tuple[float, float, float] | None = None
    #: Consecutive jogs the arm did not carry out. A run on 2026-09-21 spent 47 steps
    #: walking into the edge of the workspace while its X motion was quietly eaten by the
    #: arm's reach: 3.0 mm commanded, 0.66 mm delivered, and nothing said so.
    unfollowed_jogs: int = 0
    #: What the last jog achieved, as a fraction of what it asked for, for the status.
    last_execution_fraction: float | None = None


@dataclass(frozen=True)
class Limits:
    max_steps: int = 40
    max_total_travel_mm: float = 150.0
    stop_within_mm: float = 20.0
    plan_max_age_sec: float = 2.5
    max_depth_step_mm: float = 0.0
    max_rejections: int = 3
    #: Longest single step actually sent; a longer proposal is shortened along its own
    #: direction. The planner's step is up to 4.2 mm; going slower is a choice about how
    #: much can go wrong before the next look, not about the planner.
    max_step_mm: float = 1.5
    #: Shortest pause between two steps. Lets the belief take the new frame in, and gives
    #: a hand time to reach STOP MOTION between one motion and the next.
    min_interval_sec: float = 3.0
    #: How far the smoothed expected distance may climb back above the best smoothed value
    #: seen this run before the loop stops itself. A wrong calibration sign drives the
    #: probe away from the target and shows up here as a sustained rise, of a hundred
    #: millimetres and more. What the threshold has to clear is the belief's own
    #: excursions: 10-16 mm peak to peak with the probe stationary, and -- measured on
    #: run 20260921_1647 -- 50 mm when the posterior jumps to another vertebra and back
    #: over three ticks. Sixty leaves room above the second and still well under the first.
    max_cost_rise_mm: float = 60.0
    #: How many ticks in a row must be that far above the best before the loop stops. The
    #: median already removes single outliers; this removes short excursions.
    cost_rise_ticks: int = 4
    #: What fraction of the plan's lateral component is commanded. 1.0 is the plan as the
    #: policy wrote it. 0 keeps the probe on its cranio-caudal line, which is what the rig
    #: asked for on 2026-09-21: run 20260921_1655 started laterally aligned with L4, drove
    #: 57 mm sideways over twenty steps because the belief's lateral estimate sat at
    #: -20 mm and never responded to the motion correcting it, and ended 57 mm off
    #: laterally while its cranio-caudal error had gone from 59 mm to 2. Lowering this is
    #: an operator overriding the policy on one axis, so the run's json records it.
    #:
    #: The component scaled is the plan's base-frame X, which is the in-plane (lateral)
    #: axis under this rig's calibration -- surface_lateral_mm = [1.5, 0, 0], confirmed
    #: with axis_probe3. A calibration that rotated lateral away from base X would need
    #: this applied in the anatomical frame instead, and this parameter would be wrong.
    lateral_gain: float = 1.0
    #: How far the probe may be driven sideways from the pose the run was armed at before
    #: the lateral component is held. 0 means no limit. This bounds the axis rather than
    #: removing it: motion back toward the line is always allowed, whatever the excursion,
    #: because a limit that refuses everything once it is passed traps the run where it
    #: most needs to move -- the same mistake the reach guard made on this rig and the
    #: same repair. On a lumbar phantom the spine is some 40 mm wide, so 25 mm is already
    #: at its edge.
    max_lateral_excursion_mm: float = 25.0
    #: Whether reaching the target ends the episode. The reference runs to timeout
    #: whatever happens -- ``USNavEnv``'s ``terminate_on_success`` is False, its comment
    #: reading "their behaviour: run to timeout" -- and its retention metric is defined on
    #: the steps *after* the first entry, so an episode that stops on arrival cannot be
    #: scored for it at all. Off by default, to match.
    terminate_on_success: bool = False
    #: Ticks of cost history the median is taken over. Nine because the run's *best* is as
    #: fragile as its current value: a three-tick dip to another mode dragged a five-tick
    #: median down to 34 mm on 20260921_1647, and every later tick then read as a 50 mm
    #: rise against a value the belief had visited for three seconds. A dip has to hold
    #: for most of the window to become the bar the rest of the run is judged against.
    cost_window: int = 9
    #: How much of a commanded jog the arm has to actually deliver. Below this the plan
    #: the belief is being asked to act on is not the motion that happened, whatever the
    #: reason -- reach, a saturated controller, a held brake.
    min_execution_fraction: float = 0.5
    #: Consecutive short steps before the loop stops. One is a controller catching up.
    max_unfollowed_jogs: int = 3


@dataclass(frozen=True)
class Decision:
    jog_mm: tuple[float, float, float] | None
    reason: str
    disarm: bool = False
    #: the atlas stamp this decision consumed, so the same tick is never acted on twice
    stamp: float | None = None


def smoothed_cost(state: LoopState) -> float:
    """The median of the recent costs, or inf before there are any."""
    if not state.recent_costs:
        return math.inf
    return float(statistics.median(state.recent_costs))


def track_cost(state: LoopState, cost: float, limits: Limits) -> None:
    """Fold one tick's expected distance into the run's trend.

    Kept out of ``decide`` so the history advances once per tick, not once per call, and
    so the arithmetic that decides "wrong way" can be tested on a series rather than on
    one number.
    """
    state.recent_costs.append(float(cost))
    del state.recent_costs[:-max(1, limits.cost_window)]
    if len(state.recent_costs) < 3:
        return                                   # too early to call anything a trend
    now_mm = smoothed_cost(state)
    if now_mm > state.best_cost_mm + limits.max_cost_rise_mm:
        state.rising_ticks += 1
    else:
        state.rising_ticks = 0
    state.best_cost_mm = min(state.best_cost_mm, now_mm)


def decide(result: dict[str, Any] | None, state: LoopState, limits: Limits,
           now: float) -> Decision:
    """One jog, or none, from the latest Atlas result.

    Ordered so the cheapest and most final reasons come first: a budget that is already
    spent disarms before a fresh plan is even looked at.
    """
    if not state.armed:
        return Decision(None, "disarmed")
    if state.consecutive_rejections >= limits.max_rejections:
        return Decision(None, f"{state.consecutive_rejections} jogs rejected in a row; the "
                              "adapter's guard is refusing this motion", disarm=True)
    if state.steps_sent >= limits.max_steps:
        return Decision(None, f"step budget spent ({limits.max_steps})", disarm=True)
    if state.travel_mm >= limits.max_total_travel_mm:
        return Decision(None, f"travel budget spent ({state.travel_mm:.0f} of "
                              f"{limits.max_total_travel_mm:.0f} mm)", disarm=True)
    if not state.inference_status.startswith("running"):
        return Decision(None, f"inference is not running ({state.inference_status or 'no status'})")
    if now - state.last_sent_at < limits.min_interval_sec:
        return Decision(None, f"pausing {limits.min_interval_sec:g} s between steps")
    if not isinstance(result, dict) or result.get("status") != "ok":
        return Decision(None, "no Atlas result")
    stamp = result.get("stamp")
    if not isinstance(stamp, (int, float)) or not math.isfinite(stamp):
        return Decision(None, "Atlas result carries no stamp")
    if now - float(stamp) > limits.plan_max_age_sec:
        return Decision(None, f"plan is stale ({now - float(stamp):.1f} s)")
    if state.last_acted_stamp is not None and float(stamp) <= state.last_acted_stamp:
        return Decision(None, "already acted on this tick")
    belief = result.get("belief")
    if not isinstance(belief, dict) or belief.get("status") == "unavailable":
        return Decision(None, "no belief (no live pose); the planner has nothing to plan on",
                        stamp=float(stamp))
    plan = result.get("plan")
    if not isinstance(plan, dict):
        return Decision(None, "no plan in the result (atlas_planner is not cem, and no "
                              "world model is driving)", stamp=float(stamp))
    # The atlas route plans in millimetres and says how far it believes the target is;
    # the world-model route plans in a latent cost with no millimetre reading at all. The
    # loop drives either. What it cannot do without millimetres is judge arrival or a
    # rise in the cost, so those two tests are skipped -- the budgets, the follow-through
    # check and the adapter's own refusals still apply, and the run is scored on the
    # planted truth regardless.
    try:
        raw_now = plan.get("expected_goal_distance_now_mm")
        expected_now = None if raw_now is None else float(raw_now)
        dx, dy, dz = (float(v) for v in plan["displacement_mm"])
    except (KeyError, TypeError, ValueError) as exc:
        return Decision(None, f"plan is unreadable ({exc})", stamp=float(stamp))
    finite = [dx, dy, dz] + ([expected_now] if expected_now is not None else [])
    if not all(math.isfinite(v) for v in finite):
        return Decision(None, "plan contains non-finite numbers", disarm=True, stamp=float(stamp))
    # Arrival first: inside the tolerance the task is done, and a wander within the target
    # zone is not a wrong direction.
    if (expected_now is not None and expected_now <= limits.stop_within_mm
            and limits.terminate_on_success):
        return Decision(None, f"arrived: expected distance {expected_now:.1f} mm is within "
                              f"{limits.stop_within_mm:g} mm", disarm=True, stamp=float(stamp))
    if state.unfollowed_jogs >= limits.max_unfollowed_jogs:
        achieved = (state.last_execution_fraction or 0.0) * 100.0
        return Decision(None,
                        f"the arm is not following: the last {state.unfollowed_jogs} jogs "
                        f"moved about {achieved:.0f}% of what they asked for. The probe is "
                        "out of reach, held, or the controller is saturated -- the belief "
                        "is being shown motion that did not happen",
                        disarm=True, stamp=float(stamp))
    if expected_now is not None and state.rising_ticks >= limits.cost_rise_ticks:
        return Decision(None,
                        f"going the wrong way: the cost has sat about "
                        f"{smoothed_cost(state) - state.best_cost_mm:.0f} mm above this "
                        f"run's best {state.best_cost_mm:.0f} mm for "
                        f"{state.rising_ticks} ticks -- check the sign of "
                        "surface_cranio_caudal_mm", disarm=True, stamp=float(stamp))
    if abs(dz) > limits.max_depth_step_mm + 1e-9:
        return Decision(None, f"plan has a depth component ({dz:+.2f} mm); the surface "
                              "calibration is not in effect and depth is never commanded "
                              "automatically", disarm=True, stamp=float(stamp))
    if limits.lateral_gain != 1.0:
        dx *= limits.lateral_gain
    held = ""
    if limits.max_lateral_excursion_mm > 0 and dx != 0.0:
        excursion = state.lateral_excursion_mm
        outward = (excursion >= limits.max_lateral_excursion_mm and dx > 0) or \
                  (excursion <= -limits.max_lateral_excursion_mm and dx < 0)
        if outward:
            dx = 0.0
            held = (f"; lateral held at {excursion:+.0f} mm off the line "
                    f"(limit {limits.max_lateral_excursion_mm:g} mm, back is still allowed)")
    step = math.hypot(dx, dy)
    if step < 1e-6:
        return Decision(None, "planner proposes to stay", stamp=float(stamp))
    if step > limits.max_step_mm:
        scale = limits.max_step_mm / step
        dx, dy, step = dx * scale, dy * scale, limits.max_step_mm
    toward = (f"toward {expected_now:.0f} mm target" if expected_now is not None
              else f"on the world model's plan"
                   + (f" (cost {float(plan['cost_after']):.3f})"
                      if isinstance(plan.get("cost_after"), (int, float)) else ""))
    return Decision((dx, dy, 0.0), f"jog {step:.1f} mm {toward}{held}", stamp=float(stamp))


class AutoJog(Node):
    """Feed the planner's proposal to the jog adapter, one step per inference tick."""

    def __init__(self) -> None:
        super().__init__("deepusnav_auto_jog")
        defaults = {
            "atlas_result_topic": "/deepusnav/atlas/localisation",
            "inference_status_topic": "/deepusnav/inference/status",
            "jog_command_topic": "/deepusnav/operator/jog_command",
            "jog_status_topic": "/deepusnav/operator/jog_status",
            "status_topic": "/deepusnav/auto/status",
            "arm_service": "/deepusnav/auto/set_armed",
            "base_frame": "fr3_link0",
            "max_steps": 40,
            "max_total_travel_mm": 150.0,
            "stop_within_mm": 20.0,
            "plan_max_age_sec": 2.5,
            "max_depth_step_mm": 0.0,
            "max_rejections": 3,
            "max_step_mm": 1.5,
            "min_interval_sec": 3.0,
            "max_cost_rise_mm": 60.0,
            "cost_rise_ticks": 4,
            "cost_window": 9,
            "min_execution_fraction": 0.5,
            "max_unfollowed_jogs": 3,
            "lateral_gain": 1.0,
            "max_lateral_excursion_mm": 25.0,
            "terminate_on_success": False,
            "robot_pose_topic": "/fr3/current_pose",
        }
        for name, value in defaults.items():
            self.declare_parameter(name, value)
        p = {name: self.get_parameter(name).value for name in defaults}
        self.limits = Limits(
            max_steps=int(p["max_steps"]),
            max_total_travel_mm=float(p["max_total_travel_mm"]),
            stop_within_mm=float(p["stop_within_mm"]),
            plan_max_age_sec=float(p["plan_max_age_sec"]),
            max_depth_step_mm=float(p["max_depth_step_mm"]),
            max_rejections=int(p["max_rejections"]),
            max_step_mm=float(p["max_step_mm"]),
            min_interval_sec=float(p["min_interval_sec"]),
            max_cost_rise_mm=float(p["max_cost_rise_mm"]),
            cost_rise_ticks=int(p["cost_rise_ticks"]),
            cost_window=int(p["cost_window"]),
            min_execution_fraction=float(p["min_execution_fraction"]),
            max_unfollowed_jogs=int(p["max_unfollowed_jogs"]),
            lateral_gain=float(p["lateral_gain"]),
            max_lateral_excursion_mm=float(p["max_lateral_excursion_mm"]),
            terminate_on_success=bool(p["terminate_on_success"]),
        )
        if self.limits.max_step_mm <= 0 or self.limits.min_interval_sec < 0:
            raise ValueError("max_step_mm must be positive and min_interval_sec non-negative")
        self.base_frame = str(p["base_frame"])
        self.state = LoopState()
        self._latest: dict[str, Any] | None = None
        self._pose_mm: tuple[float, float, float] | None = None

        latched = QoSProfile(history=HistoryPolicy.KEEP_LAST, depth=1,
                             reliability=ReliabilityPolicy.RELIABLE,
                             durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.create_subscription(String, str(p["atlas_result_topic"]), self._on_atlas, latched)
        self.create_subscription(String, str(p["inference_status_topic"]),
                                 self._on_inference_status, latched)
        self.create_subscription(String, str(p["jog_status_topic"]), self._on_jog_status, 10)
        self.create_subscription(PoseStamped, str(p["robot_pose_topic"]), self._on_pose,
                                 QoSProfile(history=HistoryPolicy.KEEP_LAST, depth=1,
                                            reliability=ReliabilityPolicy.BEST_EFFORT))
        self.jog_publisher = self.create_publisher(Vector3Stamped, str(p["jog_command_topic"]), 10)
        self.status_publisher = self.create_publisher(String, str(p["status_topic"]), latched)
        self.create_service(SetBool, str(p["arm_service"]), self._set_armed)
        self.add_on_set_parameters_callback(self._on_set_parameters)
        self._publish_status("disarmed", None)
        self.get_logger().info(
            f"auto jog ready and DISARMED: arm with {p['arm_service']}; budget "
            f"{self.limits.max_steps} steps / {self.limits.max_total_travel_mm:g} mm, "
            f"<= {self.limits.max_step_mm:g} mm a step every >= {self.limits.min_interval_sec:g} s, "
            f"stops within {self.limits.stop_within_mm:g} mm, depth never commanded"
        )

    # ------------------------------------------------------------------ inputs ----
    def _on_inference_status(self, msg: String) -> None:
        self.state.inference_status = msg.data or ""

    def _on_jog_status(self, msg: String) -> None:
        try:
            accepted = bool(json.loads(msg.data).get("accepted"))
        except (json.JSONDecodeError, AttributeError, TypeError):
            return
        self.state.consecutive_rejections = 0 if accepted else self.state.consecutive_rejections + 1
        if not accepted and self.state.armed:
            self.get_logger().warning(f"jog rejected ({self.state.consecutive_rejections} in a row)")

    def _on_pose(self, msg: PoseStamped) -> None:
        pos = msg.pose.position
        self._pose_mm = (pos.x * 1000.0, pos.y * 1000.0, pos.z * 1000.0)

    def _measure_execution(self) -> None:
        """Compare what the arm did since the last jog with what that jog asked for."""
        before, asked = self.state.pose_at_last_jog_mm, self.state.last_jog_mm
        if before is None or asked is None or self._pose_mm is None:
            return
        moved = math.dist(self._pose_mm, before)
        wanted = math.hypot(asked[0], asked[1])
        if wanted < 1e-6:
            return
        fraction = moved / wanted
        self.state.last_execution_fraction = fraction
        if fraction < self.limits.min_execution_fraction:
            self.state.unfollowed_jogs += 1
            self.get_logger().warning(
                f"jog {self.state.steps_sent} moved {moved:.2f} mm of the {wanted:.2f} mm "
                f"it asked for ({100 * fraction:.0f}%)")
        else:
            self.state.unfollowed_jogs = 0
        self.state.pose_at_last_jog_mm = None

    def _on_atlas(self, msg: String) -> None:
        try:
            result = json.loads(msg.data)
        except json.JSONDecodeError:
            return
        self._latest = result if isinstance(result, dict) else None
        self._act()

    # ---------------------------------------------------------------- the loop ----
    def _act(self) -> None:
        # Before deciding: what became of the previous jog. A tick has passed since it was
        # published, which is what the arm had to carry it out.
        if self.state.armed:
            self._measure_execution()
            if self.state.pose_at_arm_mm is not None and self._pose_mm is not None:
                # Base-frame X, the in-plane axis under this rig's calibration; see
                # Limits.lateral_gain for what a rotated calibration would need instead.
                self.state.lateral_excursion_mm = (self._pose_mm[0]
                                                   - self.state.pose_at_arm_mm[0])
        decision = decide(self._latest, self.state, self.limits, time.time())
        if decision.stamp is not None:
            self.state.last_acted_stamp = decision.stamp
        latest = self._latest or {}
        cost = (latest.get("belief") or {}).get("expected_goal_distance_mm")
        stamp = latest.get("stamp")
        fresh = (isinstance(stamp, (int, float)) and math.isfinite(stamp)
                 and stamp != self.state.last_tracked_stamp)
        if self.state.armed and fresh and isinstance(cost, (int, float)) \
                and math.isfinite(cost):
            self.state.last_tracked_stamp = float(stamp)
            track_cost(self.state, float(cost), self.limits)
        if decision.disarm and self.state.armed:
            self.state.armed = False
            self.get_logger().warning(f"DISARMED: {decision.reason}")
        if decision.jog_mm is not None:
            dx, dy, dz = decision.jog_mm
            cmd = Vector3Stamped()
            cmd.header.stamp = self.get_clock().now().to_msg()
            cmd.header.frame_id = self.base_frame
            cmd.vector.x, cmd.vector.y, cmd.vector.z = dx / 1000.0, dy / 1000.0, dz / 1000.0
            self.jog_publisher.publish(cmd)
            self.state.steps_sent += 1
            self.state.travel_mm += math.hypot(dx, dy)
            self.state.last_sent_at = time.time()
            self.state.pose_at_last_jog_mm = self._pose_mm
            self.state.last_jog_mm = (dx, dy, dz)
            self.get_logger().info(f"step {self.state.steps_sent}: {decision.reason}")
        self._publish_status(decision.reason, decision.jog_mm)

    def _set_armed(self, request: SetBool.Request, response: SetBool.Response):
        if request.data:
            if not self.state.inference_status.startswith("running"):
                response.success = False
                response.message = ("not armed: inference is not running "
                                    f"({self.state.inference_status or 'no status'})")
                return response
            self.state = LoopState(armed=True, inference_status=self.state.inference_status,
                                   pose_at_arm_mm=self._pose_mm)
            response.success = True
            response.message = (f"armed: up to {self.limits.max_steps} steps / "
                                f"{self.limits.max_total_travel_mm:g} mm")
            self.get_logger().warning("ARMED -- the planner now drives the jog adapter")
            self._publish_status("armed", None)
            self._act()
        else:
            self.state.armed = False
            response.success = True
            response.message = "disarmed"
            self._publish_status("disarmed by operator", None)
        return response

    #: The numeric limits can be retuned while running -- the speed of a run is exactly
    #: the thing an operator wants to change between one arm and the next without
    #: restarting the launch.  Topic names cannot: subscriptions are made once.
    _LIVE_LIMITS = {
        "max_steps": int, "max_total_travel_mm": float, "stop_within_mm": float,
        "plan_max_age_sec": float, "max_depth_step_mm": float, "max_rejections": int,
        "max_step_mm": float, "min_interval_sec": float, "max_cost_rise_mm": float,
        "cost_rise_ticks": int, "cost_window": int,
        "min_execution_fraction": float, "max_unfollowed_jogs": int,
        "lateral_gain": float, "max_lateral_excursion_mm": float,
        "terminate_on_success": bool,
    }

    def _on_set_parameters(self, parameters) -> SetParametersResult:
        changes: dict[str, float | int] = {}
        for prm in parameters:
            kind = self._LIVE_LIMITS.get(prm.name)
            if kind is None:
                return SetParametersResult(
                    successful=False,
                    reason=f"{prm.name} is fixed at start-up; restart the node to change it")
            try:
                value = kind(prm.value)
            except (TypeError, ValueError):
                return SetParametersResult(successful=False,
                                           reason=f"{prm.name} must be a number")
            if value < 0 or (prm.name in ("max_steps", "max_step_mm", "max_rejections")
                             and value <= 0):
                return SetParametersResult(successful=False,
                                           reason=f"{prm.name} must be positive")
            changes[prm.name] = value
        self.limits = replace(self.limits, **changes)
        self.get_logger().warning("limits changed live: " + ", ".join(
            f"{k}={v}" for k, v in changes.items()))
        self._publish_status("limits changed", None)
        return SetParametersResult(successful=True)

    def _publish_status(self, reason: str, jog_mm) -> None:
        msg = String()
        msg.data = json.dumps({
            "armed": self.state.armed,
            "reason": reason,
            "jog_mm": list(jog_mm) if jog_mm is not None else None,
            "steps_sent": self.state.steps_sent,
            "travel_mm": round(self.state.travel_mm, 2),
            "best_cost_mm": (None if not math.isfinite(self.state.best_cost_mm)
                             else round(self.state.best_cost_mm, 1)),
            "consecutive_rejections": self.state.consecutive_rejections,
            "execution_fraction": (None if self.state.last_execution_fraction is None
                                   else round(self.state.last_execution_fraction, 2)),
            "unfollowed_jogs": self.state.unfollowed_jogs,
            "lateral_excursion_mm": round(self.state.lateral_excursion_mm, 1),
            "limits": self.limits.__dict__,
        }, separators=(",", ":"))
        self.status_publisher.publish(msg)


def main(args=None) -> None:
    """Run the auto jog until ROS shuts down."""
    rclpy.init(args=args)
    node = AutoJog()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()

"""Interactive control of the auto-jog loop, with the recording tied to arming.

One prompt, short commands, the live state on every line.  ``a`` starts the console
recording and arms the loop; whatever stops the loop -- arrival, a spent budget, ``d``,
``q`` -- stops the recording and finalises the mp4, and both events are printed here.
Every inference tick while armed is also appended to a CSV next to the video, so a run
is one bundle with one name: ``.mp4`` (the console), ``.json`` (the configuration in
effect), ``.csv`` (cost and proposal per tick, steps sent).

Talks to the running nodes through rclpy directly; no ``ros2 param set`` per change.

    python auto_cli.py

    a              arm + start recording      d          disarm (stops recording)
    s 2.0          max step [mm]              i 0.5      min interval [s]
    n 40           max steps                  t 150      max total travel [mm]
    w 20           stop within [mm]           r 60       cost rise that means "wrong way"
    x 0            lateral fraction (1 = the policy's plan, 0 = cranio-caudal only)
    f              flip the cranio-caudal sign
    l              live view                  q          quit (disarms first)

In the live view a single key stops the run at once -- no Enter, no command to type --
because that is the thing an operator needs to do quickly while watching the arm. Enter
goes back to the prompt and leaves the run going.
"""
import csv
import json
import os
import select
import signal
import sys
import termios
import threading
import time
import tty
from pathlib import Path

import rclpy
import rclpy.signals
from rcl_interfaces.msg import Parameter, ParameterValue
from rcl_interfaces.srv import SetParameters
from rclpy.executors import SingleThreadedExecutor
from rclpy.node import Node
from geometry_msgs.msg import PoseStamped
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
from std_msgs.msg import String
from std_srvs.srv import SetBool

sys.path.insert(0, str(Path(__file__).resolve().parent))
import record_ui  # noqa: E402  (same folder: window lookup, gst pipeline, config snapshot)
import evaluate  # noqa: E402  (same folder: the closed-loop metrics on a finished run)

from rus_wm import run_metrics  # noqa: E402

TARGET_PATH = record_ui.VIDEOS / "target_pose.json"
SENSOR = QoSProfile(history=HistoryPolicy.KEEP_LAST, depth=1,
                    reliability=ReliabilityPolicy.BEST_EFFORT)

AUTO = "/deepusnav_auto_jog"
LATCHED = QoSProfile(history=HistoryPolicy.KEEP_LAST, depth=1,
                     reliability=ReliabilityPolicy.RELIABLE,
                     durability=DurabilityPolicy.TRANSIENT_LOCAL)
FLOAT_PARAMS = {"s": "max_step_mm", "i": "min_interval_sec", "t": "max_total_travel_mm",
                "w": "stop_within_mm", "r": "max_cost_rise_mm", "x": "lateral_gain"}
INT_PARAMS = {"n": "max_steps"}


class Recording:
    """One run's mp4 + json + csv, started on arm and finalised on disarm."""

    def __init__(self, tag: str, live: dict | None = None) -> None:
        self.tag = tag
        #: What the running nodes say right now -- the profile off the inference status
        #: and the auto-jog limits off its status topic. run01 on 2026-09-21 was filed as
        #: "dino ... step4.0mm_int1.0s" while atlas was running at 3 mm every 2 s,
        #: because the snapshot shelled out to `ros2 node list`, timed out, and silently
        #: fell back to the yaml. These values are already in hand and cannot time out.
        self.live = live or {}
        self.proc = None
        self.out: Path | None = None
        self.csv_file = None
        self.csv = None
        self.snap: dict = {}
        self.started_at = 0.0
        #: The planted L4 pose the run is scored against (tools/mark_target.py), if any.
        self.target: dict | None = None

    def start(self) -> str:
        win = record_ui.find_window()
        if win is None:
            return "✗ console window not found; this run will not be recorded"
        xid, x, y, w, h = win
        record_ui.VIDEOS.mkdir(parents=True, exist_ok=True)
        self.snap = record_ui.config_snapshot(live=False)
        self.snap.update({k: v for k, v in self.live.items()
                          if k not in ("auto_jog", "surface_calibration",
                                       "_inference_params_live")})
        self.snap["_inference_params"] = {**self.snap.get("_inference_params", {}),
                                          **self.live.get("_inference_params_live", {}),
                                          **{k: self.live[k] for k in
                                             ("model_profile", "wm_planner", "wm_goal")
                                             if k in self.live}}
        # The route follows the profile that is actually running, not the one the yaml
        # names: the launch selects the model, and a vjepa run started over an atlas yaml
        # would otherwise be filed in the ledger as an atlas run.
        self.snap["route"] = ("world_model"
                              if str(self.snap.get("model_profile")) in record_ui.WM_PROFILES
                              else "atlas")
        self.snap["surface_calibration"] = {**self.snap.get("surface_calibration", {}),
                                            **self.live.get("surface_calibration", {})}
        self.snap["auto_jog"] = {**self.snap.get("auto_jog", {}),
                                 **self.live.get("auto_jog", {})}
        self.out = record_ui.VIDEOS / record_ui.video_name(self.tag, self.snap)
        self.proc = record_ui.start_recording(win, self.out, fps=15)
        self.started_at = time.time()
        if self.proc is None:
            return "✗ recording did not start (see above for why)"
        self.snap.update({"video": self.out.name, "tag": self.tag,
                          "window": {"xid": xid, "x": x, "y": y, "w": w, "h": h},
                          "started": time.strftime("%Y-%m-%d %H:%M:%S")})
        self.snap["reference"] = {
            "settings": record_ui.REFERENCE,
            "drift": record_ui.reference_drift(self.snap),
            "standing_deviations": record_ui.STANDING_DEVIATIONS,
        }
        self.snap.pop("_inference_params", None)
        if TARGET_PATH.exists():
            try:
                self.target = json.loads(TARGET_PATH.read_text())
            except (OSError, json.JSONDecodeError):
                self.target = None
        self.snap["target_pose"] = self.target
        self.out.with_suffix(".json").write_text(json.dumps(self.snap, indent=2,
                                                            ensure_ascii=False))
        self.csv_file = open(self.out.with_suffix(".csv"), "w", newline="")
        self.csv = csv.writer(self.csv_file)
        # cost_mm is the atlas belief's expected distance; cost_latent the world model's
        # goal cost. A run has one of the two, and the scorer summarises whichever it finds.
        self.csv.writerow(["t", "cost_mm", "cost_latent", "prop_x", "prop_y", "entropy_bits",
                          "steps_sent", "travel_mm", "auto_reason",
                          "robot_x_mm", "robot_y_mm", "robot_z_mm", "pos_error_mm"])
        return f"● recording started → {self.out.name}"

    def tick(self, atlas: dict, auto: dict, pose_mm=None) -> None:
        if self.csv is None:
            return
        b, p = atlas.get("belief") or {}, atlas.get("plan") or {}
        d = p.get("displacement_mm") or [None, None, None]
        xyz = ["", "", ""] if pose_mm is None else [f"{v:.2f}" for v in pose_mm]
        err = ""
        if pose_mm is not None and self.target:
            t = self.target["xyz_mm"]
            err = f"{((pose_mm[0] - t[0]) ** 2 + (pose_mm[1] - t[1]) ** 2) ** 0.5:.2f}"
        latent = p.get("cost_now") if p.get("cost_unit") == "latent" else None
        self.csv.writerow([f"{time.time() - self.started_at:.2f}",
                           f"{b.get('expected_goal_distance_mm', float('nan')):.2f}",
                           "" if latent is None else f"{float(latent):.4f}",
                           d[0], d[1], f"{b.get('entropy_bits', float('nan')):.2f}",
                           auto.get("steps_sent"), auto.get("travel_mm"), auto.get("reason"),
                           *xyz, err])
        self.csv_file.flush()

    def stop(self, reason: str) -> str:
        if self.proc is None:
            return ""
        if self.proc.poll() is None:
            self.proc.send_signal(signal.SIGINT)          # -e: EOS, mp4 gets finalised
            try:
                self.proc.wait(timeout=10)
            except Exception:
                self.proc.terminate()
        if self.csv_file:
            self.csv_file.close()
        size = self.out.stat().st_size if self.out and self.out.exists() else 0
        self.snap.update({"stopped": time.strftime("%Y-%m-%d %H:%M:%S"),
                          "stop_reason": reason, "bytes": size,
                          "duration_sec": round(time.time() - self.started_at, 1)})
        self.out.with_suffix(".json").write_text(json.dumps(self.snap, indent=2,
                                                            ensure_ascii=False))
        self.proc = None
        secs = time.time() - self.started_at
        text = (f"■ recording stopped ({reason}) {secs:.0f} s, {size/1e6:.1f} MB → {self.out}"
                + ("\n  !!! file is almost empty; encoding may have failed"
                   if size < 10_000 else ""))
        try:
            # The reported metrics for this run, and the ledger over every run so far.
            row = run_metrics.evaluate_run(self.out.with_suffix(".csv"))
            text += "\n  ▶ " + evaluate.one_line(row)
            evaluate.evaluate_all(record_ui.VIDEOS)
            text += f"\n  ▶ ledger updated: {record_ui.VIDEOS / 'results.md'}"
            if not row.get("has_target"):
                text += ("\n  ▶ no marked target, only the belief's self-reported numbers. "
                         "For the ground-truth metrics: put the probe on L4 and run "
                         "mark_target.py")
        except Exception as exc:                  # scoring must never hide the recording
            text += f"\n  (scoring failed: {exc})"
        return text


class Cli(Node):
    def __init__(self, run_tag: str) -> None:
        super().__init__("auto_cli")
        self.auto: dict = {}
        self.atlas: dict = {}
        self.inference = ""
        self.changed = threading.Event()
        self.messages: list[str] = []          # printed by the prompt loop, in order
        #: True while the prompt is blocked in input(). A run that ends by itself has to
        #: say so *then*, not the next time a key is pressed: in run01 the loop stopped at
        #: 22 s and the operator read it twenty seconds later, having watched an arm that
        #: was no longer under anyone's control.
        self.at_prompt = False
        self.recording: Recording | None = None
        self.run_tag = run_tag
        self.run_no = 0
        self._was_armed = False
        self.pose_mm: tuple[float, float, float] | None = None
        self.create_subscription(PoseStamped, "/fr3/current_pose", self._on_pose, SENSOR)
        self.create_subscription(String, "/deepusnav/auto/status", self._on_auto, LATCHED)
        self.create_subscription(String, "/deepusnav/atlas/localisation", self._on_atlas, LATCHED)
        self.create_subscription(String, "/deepusnav/inference/status",
                                 lambda m: setattr(self, "inference", m.data), LATCHED)
        self.arm_client = self.create_client(SetBool, "/deepusnav/auto/set_armed")
        self.param_client = self.create_client(SetParameters, f"{AUTO}/set_parameters")
        self.inference_params = self.create_client(
            SetParameters, "/deepusnav_inference/set_parameters")

    # -------------------------------------------------------------------- inputs ----
    def _on_auto(self, m: String) -> None:
        try:
            self.auto = json.loads(m.data)
        except json.JSONDecodeError:
            return
        armed = bool(self.auto.get("armed"))
        if self._was_armed and not armed and self.recording is not None:
            # The loop stopped itself (arrived, budget, rejections) or was disarmed.
            rec, self.recording = self.recording, None
            reason = str(self.auto.get("reason", "disarmed"))
            self.announce(f"■ run ended: {reason}")
            threading.Thread(target=lambda: self.announce(rec.stop(reason)),
                             daemon=True).start()
        self._was_armed = armed
        self.changed.set()

    def _on_pose(self, m: PoseStamped) -> None:
        p = m.pose.position
        self.pose_mm = (p.x * 1000.0, p.y * 1000.0, p.z * 1000.0)

    def _on_atlas(self, m: String) -> None:
        try:
            self.atlas = json.loads(m.data)
        except json.JSONDecodeError:
            return
        if self.recording is not None and self.auto.get("armed"):
            self.recording.tick(self.atlas, self.auto, self.pose_mm)
        self.changed.set()

    # ------------------------------------------------------------------- actions ----
    def _call(self, client, request, timeout: float = 5.0):
        if not client.wait_for_service(timeout_sec=2.0):
            return None
        fut = client.call_async(request)
        t0 = time.time()
        while not fut.done() and time.time() - t0 < timeout:
            time.sleep(0.05)
        return fut.result() if fut.done() else None

    #: Read from the inference node when a run starts, because the yaml on disk is not
    #: what is running: the launch overrides the profile, and the surface calibration can
    #: have been flipped with `f` since. The auto-jog budget comes off its status topic,
    #: which carries the live limits already.
    _NAMED_LIVE = ("model_profile", "checkpoint_path", "atlas_planner",
                   "surface_lateral_mm", "surface_cranio_caudal_mm", "surface_depth_mm",
                   "rectify_fan", "fan_apex_px", "fan_face_radius_px", "fan_half_fov_deg",
                   "fan_bottom_radius_px", "fan_mm_per_px", "fan_lateral_offset_mm",
                   "wm_planner", "wm_goal", "wm_goal_k", "wm_horizon", "wm_num_samples",
                   "wm_opt_steps", "wm_topk", "wm_var_scale", "wm_n_taken_actions",
                   "wm_momentum", "wm_candidates")

    def get_params(self, node: str, names) -> dict:
        """Parameter values of a running node, by name; missing ones are left out."""
        from rcl_interfaces.srv import GetParameters
        client = self.create_client(GetParameters, f"{node}/get_parameters")
        r = self._call(client, GetParameters.Request(names=list(names)), timeout=3.0)
        if r is None:
            return {}
        fields = {1: "bool_value", 2: "integer_value", 3: "double_value", 4: "string_value",
                  6: "bool_array_value", 7: "integer_array_value", 8: "double_array_value",
                  9: "string_array_value"}
        out = {}
        for name, value in zip(names, r.values):
            field = fields.get(value.type)
            if field:
                got = getattr(value, field)
                out[name] = list(got) if value.type >= 6 else got
        return out

    def live_facts(self) -> dict:
        """What is actually running, for the file name and the json beside the video."""
        facts: dict = {}
        got = self.get_params("/deepusnav_inference", self._NAMED_LIVE)
        for key in ("model_profile", "checkpoint_path", "atlas_planner", "wm_planner", "wm_goal"):
            if key in got:
                facts[key] = got[key]
        wm = {k: got[k] for k in got if k.startswith("wm_") and k not in ("wm_planner", "wm_goal")}
        if wm:
            facts["_inference_params_live"] = wm
        calib = {k: got[k] for k in got if k.startswith("surface_")}
        if calib:
            facts["surface_calibration"] = calib
        fan = {k: got[k] for k in got if k.startswith("fan_") or k == "rectify_fan"}
        if fan:
            fitted = bool(fan.get("rectify_fan")) and float(fan.get("fan_face_radius_px") or 0) > 0
            facts["rectification"] = {**fan, "in_effect": fitted}
        limits = self.auto.get("limits") or {}
        if limits:
            facts["auto_jog"] = dict(limits)
        return facts

    def arm(self, force: bool = False) -> str:
        if self.auto.get("armed"):
            return "already running"
        self.run_no += 1
        rec = Recording(f"{self.run_tag}{self.run_no:02d}", live=self.live_facts())
        started = rec.start()
        print("  " + started, flush=True)
        for line in (rec.snap.get("reference") or {}).get("drift", []):
            print(f"  ⚠ differs from the reference settings — {line}", flush=True)
        if self.pose_mm is not None:
            reach = (self.pose_mm[0] ** 2 + self.pose_mm[1] ** 2 + self.pose_mm[2] ** 2) ** 0.5 / 1000.0
            if reach > 0.70:
                print(f"  ⚠ TCP is {reach:.2f} m from the base, close to the FR3's 0.855 m reach: "
                      "outward steps lose most of their length to projection (measured: only 3% "
                      "of the radial component left at 0.78 m), and the loop may stop on a low "
                      "execution rate. Moving the phantom closer to the robot helps a lot",
                      flush=True)
        if rec.target:
            print(f"  ▸ scoring target: {rec.target.get('note') or 'L4'} @ "
                  f"({rec.target['xyz_mm'][0]:.0f}, {rec.target['xyz_mm'][1]:.0f}) mm, "
                  f"marked {rec.target.get('marked')}", flush=True)
        else:
            print("  ▸ no marked target (recordings/target_pose.json): this run has only "
                  "the belief's self-reported numbers, no ground-truth metrics", flush=True)
        rectification = rec.snap.get("rectification") or {}
        if rectification and not rectification.get("in_effect"):
            print("  ⚠ the encoder is fed the raw fan image (rectify_fan is not in effect) "
                  "-- run fan_fit.py --apply first", flush=True)
        if rec.proc is None and not force:
            self.run_no -= 1
            return ("✗ not armed: this run would have no recording. Fix the problem above "
                    "and press a again, or press a! to run without recording")
        r = self._call(self.arm_client, SetBool.Request(data=True))
        if r is None:
            msg = "✗ auto-jog node is not running (was the launch started?)"
        elif not r.success:
            msg = "✗ " + r.message
        else:
            self.recording = rec if rec.proc is not None else None
            self._was_armed = True
            return "✓ " + r.message + "   (l for the live view)"
        # arming failed: do not leave a recording running
        if rec.proc is not None:
            rec.stop("arm failed")
            for ext in (".mp4", ".json", ".csv"):
                try:
                    rec.out.with_suffix(ext).unlink()
                except OSError:
                    pass
            msg += "\n  recording cancelled"
        return msg

    def disarm(self, why: str = "disarmed by operator") -> str:
        r = self._call(self.arm_client, SetBool.Request(data=False))
        out = ("✗ auto-jog node is not running" if r is None
               else ("✓ " if r.success else "✗ ") + r.message)
        if self.recording is not None:
            rec, self.recording = self.recording, None
            self._was_armed = False
            out += "\n  " + rec.stop(why)
        return out

    def flip_cranio_caudal(self) -> str:
        """Negate the cranio-caudal calibration column on the running inference node.

        The one repair a first run calls for: a probe driven away from the target means
        that column's sign is inverted, and the node applies a new calibration live.
        """
        if self.auto.get("armed"):
            return "✗ stop first (d), then flip"
        current = self.get_params("/deepusnav_inference",
                                  ["surface_cranio_caudal_mm"]).get("surface_cranio_caudal_mm")
        if not current or not any(current):
            return "✗ cannot read the current calibration (is the inference node running?)"
        flipped = [-v for v in current]
        pv = ParameterValue()
        pv.type, pv.double_array_value = 8, flipped
        r = self._call(self.inference_params, SetParameters.Request(
            parameters=[Parameter(name="surface_cranio_caudal_mm", value=pv)]))
        if r is None:
            return "✗ inference node is not running"
        res = r.results[0]
        if not res.successful:
            return f"✗ {res.reason}"
        return (f"✓ cranio-caudal direction flipped {[round(v, 2) for v in current]} → "
                f"{[round(v, 2) for v in flipped]} (belief window reset; press a to start again)")

    def adapter_step_limit_mm(self) -> float | None:
        """The jog adapter's own ceiling, so a step it will reject is refused here first.

        Set the loop's step above it and every jog comes back rejected; three of those
        disarm the run with a reason that reads like the planner's fault.
        """
        got = self.get_params("/deepusnav_jog_adapter", ["max_jog_step_mm"])
        value = got.get("max_jog_step_mm")
        return float(value) if isinstance(value, (int, float)) and value > 0 else None

    def policy_reach_mm(self) -> float | None:
        """How far the policy's own saturated action reaches under the live calibration."""
        got = self.get_params("/deepusnav_inference",
                              ["surface_lateral_mm", "surface_cranio_caudal_mm",
                               "surface_depth_mm"])
        return record_ui.policy_max_step_mm({"surface_calibration": got}) if got else None

    def set_param(self, name: str, value) -> str:
        pv = ParameterValue()
        if isinstance(value, int):
            pv.type, pv.integer_value = 2, value
        else:
            pv.type, pv.double_value = 3, float(value)
        r = self._call(self.param_client,
                       SetParameters.Request(parameters=[Parameter(name=name, value=pv)]))
        if r is None:
            return "✗ auto-jog node is not running"
        res = r.results[0]
        return f"✓ {name} = {value}" if res.successful else f"✗ {res.reason}"

    # -------------------------------------------------------------------- display ----
    def line(self) -> str:
        a, lim = self.auto, self.auto.get("limits", {})
        b, p = self.atlas.get("belief") or {}, self.atlas.get("plan") or {}
        state = "no-node" if not a else ("ARMED ●" if a.get("armed") else "idle   ")
        cost = b.get("expected_goal_distance_mm")
        # The world-model route has no millimetre reading; what it descends is the goal
        # cost, so the header shows that instead rather than a dash.
        latent = p.get("cost_now") if p.get("cost_unit") == "latent" else None
        prop = p.get("displacement_mm")
        inf = self.inference.split("|")[0].strip()[:24] if self.inference else "no inference"
        rec = "  REC" if self.recording is not None else ""
        s = (f"[{state}{rec}] steps {a.get('steps_sent', '-')}/{lim.get('max_steps', '-')}  "
             f"travel {a.get('travel_mm', '-')}/{lim.get('max_total_travel_mm', '-')} mm"
             f"  | cost {cost:.1f} mm" if cost is not None else
             f"[{state}{rec}] steps {a.get('steps_sent', '-')}/{lim.get('max_steps', '-')}  "
             f"travel {a.get('travel_mm', '-')}/{lim.get('max_total_travel_mm', '-')} mm  | "
             + (f"cost {float(latent):.3f} (latent)" if latent is not None else "cost --"))
        if prop:
            s += f"  propose X{prop[0]:+.1f} Y{prop[1]:+.1f}"
        s += (f"  | step {lim.get('max_step_mm', '-')} mm every {lim.get('min_interval_sec', '-')} s"
              f"  | {inf}")
        if a.get("reason") not in (None, "disarmed", "armed"):
            s += f"\n         ↳ {a.get('reason')}"
        return s

    def announce(self, text: str) -> None:
        """Print now if the prompt is waiting, otherwise queue it for the prompt loop."""
        if self.at_prompt:
            print(f"\a\n  {text}\n\n{self.line()}\n> ", end="", flush=True)
        else:
            self.messages.append(text)

    def flush_messages(self) -> None:
        while self.messages:
            print("  " + self.messages.pop(0), flush=True)


HELP = """  a arm + start recording   d stop (and stop recording)   s <mm> step   i <s> interval
  n <steps> max steps   t <mm> total travel   w <mm> arrival threshold
  r <mm> cost rise that means "wrong way"   f flip the cranio-caudal sign
  x <0-1> lateral fraction (1 = the policy's plan, 0 = along the spine only)
  l live view [any key there stops at once, Enter returns]   Enter refresh   q quit (stops first)"""


def live_view(node: "Cli") -> None:
    """Stream the state; any single key stops the run, Enter returns to the prompt.

    Raw mode so a keypress lands without Enter: while an arm is moving, the stop has to
    be one keystroke, not a line to finish typing.
    """
    print("  live -- [any key = stop now], Enter = back to the prompt")
    fd = sys.stdin.fileno()
    try:
        saved = termios.tcgetattr(fd)
    except termios.error:            # not a tty (piped input): fall back to line mode
        saved = None
        print("  (input is not a terminal; press Enter to return)")
    if saved is not None:
        tty.setcbreak(fd)
    last, said_done = "", False
    try:
        while True:
            if select.select([sys.stdin], [], [], 0.25)[0]:
                key = sys.stdin.read(1)
                if key in ("\n", "\r"):
                    print("  ← back to the prompt (the run continues)")
                    return
                print(f"  ⏹ key '{key.strip() or 'space'}' pressed -- stopping now", flush=True)
                if saved is not None:
                    termios.tcsetattr(fd, termios.TCSADRAIN, saved)
                    saved = None
                print("  " + node.disarm("stopped by key in live view"))
                return
            node.flush_messages()
            cur = node.line()
            if cur != last:
                print("  " + cur.replace("\n         ", " "), flush=True)
                last = cur
            if not said_done and node.auto and not node.auto.get("armed") \
                    and node.recording is None and str(node.auto.get("reason", "")).startswith(
                        ("arrived", "going the wrong", "step budget", "travel budget")):
                said_done = True          # once: the state line keeps changing on its own
                print(f"  >>> run ended: {node.auto.get('reason')}\n"
                      "  >>> press any key to return to the prompt")
    finally:
        if saved is not None:
            termios.tcsetattr(fd, termios.TCSADRAIN, saved)


def main() -> int:
    tag = sys.argv[1] if len(sys.argv) > 1 else "run"
    # rclpy's own SIGINT handler tears the context down before this process sees the
    # KeyboardInterrupt, and the disarm that follows then fails with "node's context is
    # invalid" -- which on 2026-09-21 meant a Ctrl-C during a run could not stop the loop
    # it was meant to stop. Handling the signal here keeps the context alive long enough
    # to disarm and finalise the recording.
    rclpy.init(signal_handler_options=rclpy.signals.SignalHandlerOptions.NO)
    node = Cli(tag)
    # An explicit executor so the spin can be stopped before shutdown: tearing the context
    # down under a thread still inside rclpy.spin() aborts the process on exit.
    executor = SingleThreadedExecutor()
    executor.add_node(node)
    spinner = threading.Thread(target=executor.spin, daemon=True)
    spinner.start()
    time.sleep(1.0)
    print(f"  videos/logs → {record_ui.VIDEOS}   file name prefix {tag}01, {tag}02 ...")
    print(HELP)
    try:
        while True:
            node.flush_messages()
            node.at_prompt = True
            try:
                cmd = input(f"\n{node.line()}\n> ").strip()
            except EOFError:
                cmd = "q"
            finally:
                node.at_prompt = False
            node.flush_messages()
            parts = cmd.split()
            if not parts:
                continue
            op, arg = parts[0].lower(), (parts[1] if len(parts) > 1 else None)
            if op == "q":
                if node.auto.get("armed") or node.recording is not None:
                    print("  " + node.disarm("quit"))
                break
            elif op in ("a", "a!"):
                print("  " + node.arm(force=(op == "a!")))
            elif op == "d":
                print("  " + node.disarm())
            elif op == "f":
                print("  " + node.flip_cranio_caudal())
            elif op == "l":
                live_view(node)
            elif op in FLOAT_PARAMS and arg is not None:
                try:
                    value = float(arg)
                except ValueError:
                    print("  a number is required")
                    continue
                ceiling = node.adapter_step_limit_mm() if op == "s" else None
                if ceiling is not None and value > ceiling:
                    print(f"  ✗ the jog adapter accepts at most {ceiling:g} mm per step; "
                          f"at {value:g} every step would be rejected")
                    continue
                print("  " + node.set_param(FLOAT_PARAMS[op], value))
                if op == "s":
                    reach = node.policy_reach_mm()
                    if reach is not None and value < reach - 1e-6:
                        print(f"  ⚠ the model itself steps {reach:.2f} mm; {value:g} clips "
                              f"every tick by {100 * (1 - value / reach):.0f}% -- the step "
                              f"length is the model's to choose; set {reach:.2f} or above "
                              "and it is fully in control")
            elif op in INT_PARAMS and arg is not None:
                try:
                    print("  " + node.set_param(INT_PARAMS[op], int(arg)))
                except ValueError:
                    print("  an integer is required")
            elif op in ("h", "?"):
                print(HELP)
            else:
                print("  unknown command")
                print(HELP)
    except KeyboardInterrupt:
        print()
        if node.auto.get("armed") or node.recording is not None:
            try:
                print("  " + node.disarm("Ctrl-C"))
            except Exception as exc:                  # never leave the arm running quietly
                print(f"  ✗ Ctrl-C did not stop the loop ({exc}) -- press STOP MOTION on the "
                      "console now, or run python stop.py in another terminal")
    finally:
        # A second Ctrl-C during teardown used to abort the process: the KeyboardInterrupt
        # landed between shutting the executor down and joining its thread, so the context
        # went away with the spin still inside it and C++ called terminate. The teardown
        # runs to the end whatever arrives, and only then is the signal let through.
        interrupted = False
        for step in (lambda: time.sleep(0.3),
                     node.flush_messages,
                     lambda: executor.shutdown(timeout_sec=2.0),   # makes spin() return
                     lambda: spinner.join(timeout=3.0),
                     node.destroy_node,
                     lambda: rclpy.shutdown() if rclpy.ok() else None):
            while True:
                try:
                    step()
                except KeyboardInterrupt:
                    interrupted = True
                    continue                    # the same step, now without the signal
                except Exception:
                    pass                        # a teardown step that fails must not
                break                           # stop the ones after it
        if interrupted:
            print("  (cleanup finished)")
    return 0


if __name__ == "__main__":
    sys.exit(main())

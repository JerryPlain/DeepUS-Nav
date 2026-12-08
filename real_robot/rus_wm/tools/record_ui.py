"""Record the operator console during a run, named by what was running.

Captures the DeepUSNav console window (X11, GStreamer, the Jetson's hardware H.264
encoder) into the repository's recordings/, and writes a JSON sidecar next to the video with the
model profile, checkpoint, atlas artifacts, surface calibration and auto-jog budget in
effect -- so a video can be matched to its configuration without guessing from the name.

    python record_ui.py run01            # records until Ctrl-C ...
    python record_ui.py run01 --auto     # ... or until the auto-jog loop disarms itself
                                         #     after having been armed (the run ended)

The file name carries the essentials:
    20260920_2115__atlas__cem__step1.5mm_int3s__run01.mp4
"""
import argparse
import json
import os
import re
import signal
import subprocess
import sys
import time
from pathlib import Path

DISPLAY = os.environ.get("DISPLAY", ":1")
#: Where every recording lands: the mp4 + json + csv of a run and fan_fit's images. Inside
#: the repository, next to the code that made them, and kept out of git by .gitignore --
#: one run is 50 MB and GitHub refuses files over 100 MB. DEEPUSNAV_RECORDINGS overrides
#: it for a machine that wants them elsewhere. The bags stay in ~/deepusnav_bags: with
#: the ultrasound in them they run to gigabytes.
VIDEOS = Path(os.environ.get("DEEPUSNAV_RECORDINGS",
                             Path(__file__).resolve().parents[1] / "recordings"))
#: The yaml whose settings a recording reports. A sourced workspace installs it under
#: share/rus_wm/config; off the robot (and in the tests) the package's own copy is the
#: same file. DEEPUSNAV_CONFIG overrides both.
def _config_path() -> Path:
    override = os.environ.get("DEEPUSNAV_CONFIG")
    if override:
        return Path(override).expanduser()
    try:
        from ament_index_python.packages import get_package_share_directory

        installed = Path(get_package_share_directory("rus_wm")) / "config/deepusnav_console.yaml"
        if installed.exists():
            return installed
    except Exception:
        pass
    return Path(__file__).resolve().parents[1] / "config/deepusnav_console.yaml"


CONFIG = _config_path()
WINDOW_TITLE = "FR3 Operator Console"


def find_window() -> tuple[str, int, int, int, int] | None:
    """(xid, x, y, w, h) of the console window, by its exact title, or None."""
    out = subprocess.run(["xwininfo", "-root", "-tree"], capture_output=True, text=True,
                         env={**os.environ, "DISPLAY": DISPLAY}).stdout
    for line in out.splitlines():
        if WINDOW_TITLE in line:
            m = re.search(r"^\s*(0x[0-9a-f]+)\s.*?(\d+)x(\d+)\+(-?\d+)\+(-?\d+)\s+\+(-?\d+)\+(-?\d+)",
                          line)
            if m:
                xid, w, h, _, _, ax, ay = m.groups()
                return xid, int(ax), int(ay), int(w), int(h)
    return None


_LIVE_NODES: set[str] | None = None


def live_nodes() -> set[str]:
    """Which nodes are up, probed once: `ros2 param get` on an absent node waits for
    discovery, and eight of those in a row stalled the recorder for longer than a run."""
    global _LIVE_NODES
    if _LIVE_NODES is None:
        try:
            out = subprocess.run(["ros2", "node", "list"], capture_output=True, text=True,
                                 timeout=3).stdout
            _LIVE_NODES = {l.strip() for l in out.splitlines() if l.strip()}
        except (subprocess.TimeoutExpired, FileNotFoundError):
            _LIVE_NODES = set()
    return _LIVE_NODES


def live_param(node: str, name: str) -> str | None:
    """A parameter of a running node, or None if the node is not up."""
    if node not in live_nodes():
        return None
    try:
        out = subprocess.run(["ros2", "param", "get", node, name], capture_output=True,
                             text=True, timeout=2).stdout
    except (subprocess.TimeoutExpired, FileNotFoundError):
        return None
    m = re.search(r"value is:\s*(.*)$", out.strip())
    return m.group(1).strip() if m else None


def config_snapshot(live: bool = True) -> dict:
    """What is in effect: live parameters where the nodes are up, the yaml otherwise."""
    import yaml
    cfg = yaml.safe_load(CONFIG.read_text()) if CONFIG.exists() else {}
    inf = cfg.get("deepusnav_inference", {}).get("ros__parameters", {})
    auto = cfg.get("deepusnav_auto_jog", {}).get("ros__parameters", {})
    lp = live_param if live else (lambda node, name: None)
    profile = lp("/deepusnav_inference", "model_profile") or inf.get("model_profile")
    snap = {
        "model_profile": profile,
        # Which route drove: the two plan in different currencies and are scored under
        # different keys, and the profile name alone is read by hand too easily.
        "route": "world_model" if str(profile) in WM_PROFILES else "atlas",
        "checkpoint_path": lp("/deepusnav_inference", "checkpoint_path")
                           or inf.get("checkpoint_path"),
        "atlas_index_path": inf.get("atlas_index_path"),
        "atlas_target_path": inf.get("atlas_target_path"),
        "atlas_population_frame_path": inf.get("atlas_population_frame_path"),
        "atlas_planner": inf.get("atlas_planner"),
        "atlas_belief": {k: inf.get(k) for k in
                         ("atlas_belief_window", "atlas_belief_k", "atlas_belief_h_mm")},
        "cem": {k: inf.get(k) for k in ("cem_num_samples", "cem_opt_steps", "cem_topk")},
        "surface_calibration": {k: inf.get(k) for k in
                                ("surface_lateral_mm", "surface_cranio_caudal_mm",
                                 "surface_depth_mm", "surface_voxel_mm")},
        "auto_jog": {k: (lp("/deepusnav_auto_jog", k) or auto.get(k)) for k in
                     ("max_steps", "max_total_travel_mm", "max_step_mm", "min_interval_sec",
                      "stop_within_mm", "max_depth_step_mm")},
        "inference_rate_hz": inf.get("inference_rate_hz"),
        "require_live_pose": inf.get("require_live_pose"),
        "_inference_params": {k: inf.get(k) for k in
                              (*REFERENCE, *REFERENCE_WM, "wm_planner", "wm_goal",
                               "model_profile")},
    }
    return snap


#: What the reference implementation runs with, so a recording can say whether it was
#: made with the reference settings. From ``deepusnav/src/deepusnav/planner.py`` (the
#: ``ActionCEMPolicy`` and belief-policy dataclass defaults) and
#: ``scripts/experiments/run_closed_loop.py`` (the closed-loop experiment's defaults).
#: Read once, by hand, on 2026-09-21; if the reference moves, this has to move with it.
REFERENCE = {
    "atlas_belief_window": 3,
    "atlas_belief_k": 32,
    "atlas_belief_h_mm": 10.0,
    "atlas_k": 8,
    "cem_num_samples": 300,
    "cem_opt_steps": 10,
    "cem_topk": 30,
    "cem_seed": 0,
}

#: The world-model rows' constants: run_closed_loop.py's defaults, which are DINO-WM's
#: planning constants (horizon 5, 300 samples, 10 steps, top-30, 5 taken), the appearance
#: goal's k = 5 nearest exemplars, and the greedy variant's 8 candidates.
REFERENCE_WM = {
    "wm_horizon": 5, "wm_num_samples": 300, "wm_opt_steps": 10, "wm_topk": 30,
    "wm_var_scale": 1.0, "wm_n_taken_actions": 5, "wm_momentum": 0.0,
    "wm_goal_k": 5, "wm_candidates": 8,
}
WM_PROFILES = ("dino", "vjepa")

#: Where the robot cannot do what the simulator does, or is deliberately held back. These
#: are not settings that could be matched by editing the yaml, which is why they are
#: listed rather than compared.
STANDING_DEVIATIONS = [
    "rotation is planned but never commanded: the loop publishes a translation and the "
    "jog adapter moves a position, while the reference environment applies d_alpha",
    "depth is never commanded (surface_depth_per_step_mm = 0): the reference re-reads "
    "the height map so the probe follows the skin, here the motion is a slide in the "
    "calibrated plane",
    "the run stops on budgets, on a jog the adapter rejects, and on a sustained rise in "
    "the cost -- real-rig safety stops with no analogue in the simulated episode",
    "the rig's probe is a curved array and the atlas was fitted on SonoGym's linear array; "
    "with rectify_fan in effect the scanner's sector is resampled into the atlas's "
    "75 x 100 mm window before encoding (see 'rectification' for the numbers), otherwise "
    "the raw sector is fed",
]


def policy_max_step_mm(snap: dict) -> float | None:
    """The longest step the policy itself can ask for under this calibration.

    The action is bounded to [-1, 1] and scaled by the reference's own ACTION_SCALE, so
    the policy already decides its step: it saturates while the target is far and shrinks
    by itself within a few mm of it. Anything the loop clips below this number is the
    operator overriding the policy, on every tick, which is worth saying out loud.
    """
    calib = snap.get("surface_calibration") or {}
    try:
        import numpy as np
        from rus_wm.surface_motion import SurfaceMotionModel, basis_from_axes
        depth = calib.get("surface_depth_mm")
        motion = SurfaceMotionModel(basis_mm=basis_from_axes(
            calib["surface_lateral_mm"], calib["surface_cranio_caudal_mm"],
            depth_mm=depth if depth and any(depth) else None))
        full, _ = motion.displacements(np.array([[1.0, -1.0, 0.0]]))
        return float(np.linalg.norm(full[0]))
    except Exception:
        return None


def reference_drift(snap: dict) -> list[str]:
    """Which of the reference's settings this run did not match, and by how much.

    An atlas run is held to the belief's and the CEM's constants; a world-model run to
    DINO-WM's planning constants and the appearance goal's. Each route is held to its own
    reference.
    """
    inf = snap.get("_inference_params", {})
    out = []
    world_model = str(snap.get("model_profile") or inf.get("model_profile")) in WM_PROFILES
    table = REFERENCE_WM if world_model else REFERENCE
    for name, want in table.items():
        got = inf.get(name)
        if got is None:
            out.append(f"{name}: not configured here (reference {want})")
        elif got != want:
            out.append(f"{name}: {got} here, {want} in the reference")
    if world_model:
        planner = str(inf.get("wm_planner", "cem"))
        if planner != "cem":
            out.append(f"wm_planner: {planner} here; the main world-model rows plan "
                       "with cem (MPC around CEM), greedy is its one-step ablation")
        goal = str(inf.get("wm_goal", "atlas_appearance"))
        if goal != "atlas_appearance":
            out.append(f"wm_goal: {goal} here; the deployable goal is atlas_appearance. A "
                       "single goal picture is the oracle protocol -- an upper bound, not a "
                       "deployable score")
    reach = policy_max_step_mm(snap)
    clip = (snap.get("auto_jog") or {}).get("max_step_mm")
    if reach is not None and clip is not None and float(clip) < reach - 1e-6:
        out.append(f"max_step_mm: {float(clip):g} mm here clips the policy's own "
                   f"{reach:.2f} mm step on every tick ({100 * (1 - float(clip) / reach):.0f}% "
                   "shorter); the reference lets the action decide the step")
    gain = (snap.get("auto_jog") or {}).get("lateral_gain")
    if gain is not None and float(gain) != 1.0:
        out.append(f"lateral_gain: {float(gain):g} here, 1 in the reference -- the "
                   "operator is commanding only part of the policy's lateral component "
                   "(0 = the probe is held to its cranio-caudal line)")
    steps = (snap.get("auto_jog") or {}).get("max_steps")
    if steps is not None and int(steps) != 60:
        out.append(f"max_steps: {steps} here, 60 in the closed-loop experiment "
                   "(a shorter leash on the rig, not a different policy)")
    if (snap.get("auto_jog") or {}).get("terminate_on_success"):
        out.append("terminate_on_success: true here, false in the reference, which runs "
                   "every episode to its step budget; retention@30mm is defined on the "
                   "steps after the first entry and cannot be scored on a run that stopped")
    return out


def video_name(tag: str, snap: dict) -> str:
    step = snap["auto_jog"].get("max_step_mm") or "?"
    interval = snap["auto_jog"].get("min_interval_sec") or "?"
    profile = snap.get("model_profile") or "unknown"
    if str(profile) in WM_PROFILES:
        # config_snapshot files the world-model settings under _inference_params, beside
        # the rest of what the drift check compares; a caller may also pass them flat.
        inf = snap.get("_inference_params") or {}
        planner = (f"wm-{snap.get('wm_planner') or inf.get('wm_planner') or 'cem'}"
                   f"-{snap.get('wm_goal') or inf.get('wm_goal') or 'appearance'}")
    else:
        planner = snap.get("atlas_planner") or "noplan"
    return (f"{time.strftime('%Y%m%d_%H%M')}__{profile}__{planner}"
            f"__step{step}mm_int{interval}s__{tag}.mp4")


def screen_size() -> tuple[int, int] | None:
    """The X screen in pixels, or None if it cannot be read."""
    try:
        out = subprocess.run(["xdpyinfo"], capture_output=True, text=True, timeout=5,
                             env={**os.environ, "DISPLAY": DISPLAY}).stdout
    except (subprocess.TimeoutExpired, FileNotFoundError):
        return None
    m = re.search(r"dimensions:\s+(\d+)x(\d+) pixels", out)
    return (int(m.group(1)), int(m.group(2))) if m else None


def capture_source(xid: str, x: int, y: int, w: int, h: int
                   ) -> tuple[list[str], int, int, str]:
    """ximagesrc arguments for this window, the size they yield, and a warning or "".

    By window id is the right grab when the window is wholly on screen: the capture
    follows it if it moves. A window hanging off an edge cannot be grabbed that way at
    all -- X's shared-memory fetch fails with BadMatch and gst exits having written
    nothing, which is how run01 on 2026-09-21 produced a 0-byte mp4 after both encoders
    were blamed. Fall back to the region of the screen the window does cover, which does
    not follow the window but does record.
    """
    src = ["ximagesrc", "use-damage=0"]
    screen = screen_size()
    if screen is None:
        return src + [f"xid={int(xid, 16)}"], w, h, ""
    sw, sh = screen
    vx0, vy0, vx1, vy1 = max(x, 0), max(y, 0), min(x + w, sw), min(y + h, sh)
    if (vx0, vy0, vx1, vy1) == (x, y, x + w, y + h):
        return src + [f"xid={int(xid, 16)}"], w, h, ""
    vw, vh = max(vx1 - vx0, 0), max(vy1 - vy0, 0)
    if vw < 200 or vh < 200:
        return [], 0, 0, (f"the console window is almost entirely off screen "
                          f"({vw}x{vh} px visible) and cannot be recorded. Drag it back to "
                          "the middle of the screen and try again")
    src += [f"startx={vx0}", f"starty={vy0}", f"endx={vx1 - 1}", f"endy={vy1 - 1}"]
    return src, vw, vh, (f"part of the window is off screen ({x:+d},{y:+d}); capturing the "
                         f"visible {vw}x{vh} region instead. The region does not follow the "
                         "window, so do not move the window while recording. To record the "
                         "whole window, drag it fully onto the screen first")


def gst_pipeline(source: list[str], w: int, h: int, out: Path, fps: int = 15,
                 hardware: bool = True) -> list[str]:
    # Even dimensions for H.264.
    w, h = w - (w % 2), h - (h % 2)
    common = (["gst-launch-1.0", "-e"] + source +
              ["!", f"video/x-raw,framerate={fps}/1", "!", "videoconvert", "!",
               "videoscale", "!", f"video/x-raw,width={w},height={h}", "!"])
    if hardware:   # the Jetson encoder: verified to produce a playable mp4 on this box
        enc = ["nvvidconv", "!", "video/x-raw(memory:NVMM),format=NV12", "!",
               "nvv4l2h264enc", "bitrate=6000000", "insert-sps-pps=1"]
    else:          # software fallback, also verified
        enc = ["x264enc", "tune=zerolatency", "speed-preset=ultrafast", "bitrate=6000"]
    return common + enc + ["!", "h264parse", "!", "qtmux", "!", "filesink", f"location={out}"]


def start_recording(win: tuple[str, int, int, int, int], out: Path, fps: int
                    ) -> subprocess.Popen | None:
    """Start the hardware pipeline, fall back to software, or return None saying why.

    gst's own diagnosis goes to ``<out>.gst.log``: the pipe it used to be given was never
    read, so the one line that said what was actually wrong (an X error, not the encoder)
    was thrown away.
    """
    xid, x, y, w, h = win
    source, cw, ch, warning = capture_source(xid, x, y, w, h)
    if warning:
        print("  ⚠ " + warning)
    if not source:
        return None
    env = {**os.environ, "DISPLAY": DISPLAY}
    log = out.with_suffix(".gst.log")
    for hardware in (True, False):
        with open(log, "a") as sink:
            sink.write(f"\n=== {'hardware' if hardware else 'software'} ===\n")
            sink.flush()
            proc = subprocess.Popen(gst_pipeline(source, cw, ch, out, fps, hardware),
                                    env=env, stdout=sink, stderr=subprocess.STDOUT,
                                    text=True)
        time.sleep(3.0)
        if proc.poll() is None and out.exists() and out.stat().st_size > 0:
            print(f"  encoder: {'nvv4l2h264enc (hardware)' if hardware else 'x264enc (software)'}"
                  f"  {cw}x{ch}")
            return proc
        if proc.poll() is None:
            proc.send_signal(signal.SIGINT)
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
        print("  " + ("hardware encoding pipeline did not start, falling back to software ..."
                      if hardware
                      else f"software encoding did not start either. gst's output is in "
                           f"{log.name}:"))
    for line in [ln for ln in log.read_text().splitlines() if ln.strip()][-4:]:
        print("    " + line)
    return None


def main() -> int:
    global WINDOW_TITLE
    ap = argparse.ArgumentParser()
    ap.add_argument("tag", nargs="?", default=time.strftime("%H%M%S"))
    ap.add_argument("--auto", action="store_true",
                    help="stop when the auto-jog loop disarms after having been armed")
    ap.add_argument("--fps", type=int, default=15)
    ap.add_argument("--title", default=WINDOW_TITLE,
                    help="substring of the window title to record")
    args = ap.parse_args()

    WINDOW_TITLE = args.title
    win = find_window()
    if win is None:
        print(f"  no window with '{WINDOW_TITLE}' in its title -- is the console open? "
              f"(DISPLAY={DISPLAY})")
        return 2
    xid, x, y, w, h = win
    VIDEOS.mkdir(parents=True, exist_ok=True)
    # Name from the yaml alone so the capture starts at once; the live values (which
    # profile is actually running, the auto-jog budget in effect) go into the sidecar
    # once the recording is already rolling.
    quick = config_snapshot(live=False)
    out = VIDEOS / video_name(args.tag, quick)
    sidecar = out.with_suffix(".json")
    print(f"  window {xid}  {w}x{h}+{x}+{y}")
    print(f"  recording → {out}")
    proc = start_recording(win, out, args.fps)
    if proc is None:
        return 3
    stop_reason = "Ctrl-C"
    try:
        snap = config_snapshot(live=True)
    except KeyboardInterrupt:
        snap = quick
        stop_reason = "Ctrl-C"
    snap.update({"video": out.name, "window": {"xid": xid, "x": x, "y": y, "w": w, "h": h},
                 "started": time.strftime("%Y-%m-%d %H:%M:%S"), "tag": args.tag})
    sidecar.write_text(json.dumps(snap, indent=2, ensure_ascii=False))
    print(f"  config → {sidecar.name}  (profile={snap.get('model_profile')})")

    def finish(reason: str) -> None:
        nonlocal stop_reason
        stop_reason = reason
        if proc.poll() is None:
            proc.send_signal(signal.SIGINT)      # -e: EOS so the mp4 is finalised
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.terminate()

    try:
        if args.auto:
            import rclpy
            from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
            from std_msgs.msg import String
            rclpy.init()
            node = rclpy.create_node("record_ui")
            seen_armed = {"v": False, "done": False, "why": ""}

            def on_status(m):
                try:
                    d = json.loads(m.data)
                except json.JSONDecodeError:
                    return
                if d.get("armed"):
                    seen_armed["v"] = True
                elif seen_armed["v"]:
                    seen_armed["done"], seen_armed["why"] = True, d.get("reason", "")
            q = QoSProfile(history=HistoryPolicy.KEEP_LAST, depth=1,
                           reliability=ReliabilityPolicy.RELIABLE,
                           durability=DurabilityPolicy.TRANSIENT_LOCAL)
            node.create_subscription(String, "/deepusnav/auto/status", on_status, q)
            print("  --auto: stops by itself once auto-jog has been armed and then disarms")
            while proc.poll() is None and not seen_armed["done"]:
                rclpy.spin_once(node, timeout_sec=0.5)
            rclpy.shutdown()
            if seen_armed["done"]:
                time.sleep(2.0)                  # catch the final console state
                finish(f"auto-jog disarmed: {seen_armed['why']}")
        else:
            while proc.poll() is None:
                time.sleep(0.5)
    except KeyboardInterrupt:
        finish("Ctrl-C")
    finally:
        finish(stop_reason)
        err = proc.stderr.read() if proc.stderr else ""
        size = out.stat().st_size if out.exists() else 0
        snap.update({"stopped": time.strftime("%Y-%m-%d %H:%M:%S"), "stop_reason": stop_reason,
                     "bytes": size})
        sidecar.write_text(json.dumps(snap, indent=2, ensure_ascii=False))
        print(f"\n  stopped: {stop_reason}   {size/1e6:.1f} MB   {out}")
        if size < 10_000:
            print("  !!! file is almost empty; the encoding pipeline may have failed:\n"
                  + "\n".join("     " + l for l in err.strip().splitlines()[-6:]))
            return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""Measure the scanner's sector on the live picture and set the rectifier from it.

The atlas was fitted on a linear array's rectangle; the rig's probe draws a sector. The
inference node can resample the sector into the atlas's 75 x 100 mm window, but it needs
to know where the fan sits in the frame it receives and how many millimetres one screen
pixel is.  This measures the first from the picture and pins the second from lengths the
operator knows -- the depth setting shown on the scanner and the probe's curvature radius
(stamped on the probe, or in its data sheet) -- then shows what the encoder would see, and
can push the numbers to the running node without a restart.

    python fan_fit.py --depth-cm 10 --probe-radius-mm 60           # measure, show, print the yaml
    python fan_fit.py --depth-cm 10 --probe-radius-mm 60 --apply   # ... and set the node live
    python fan_fit.py                                              # measure only; table of scales

Move the probe slowly for the 20 seconds it takes, so that every part of the sector lights
up once: the fit reads the brightest value that every pixel has shown.  The fan's centre
and the face radius come from the arc of the transducer's face and need no more than one
picture.  The far arc does need the seconds, and the two lengths say whether it was seen:
with both given, a scale is refused when they contradict each other.

Everything is written to recordings/fan_fit/<time>/ in the repository: the brightest picture
with the fitted fan and the window drawn on it, the rectified window itself, and the
whole scanner screen (for reading the depth readout) when the publisher offers it.

The numbers depend on the crop and on the scanner's depth setting.  Change either, run
this again.
"""
import argparse
import json
import sys
import threading
import time
from pathlib import Path

import cv2
import numpy as np
import rclpy
from cv_bridge import CvBridge
from rcl_interfaces.msg import Parameter, ParameterValue
from rcl_interfaces.srv import SetParametersAtomically
from rclpy.executors import SingleThreadedExecutor
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from sensor_msgs.msg import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import record_ui  # noqa: E402

from rus_wm.fan_rectify import (FanRectifier, brightest, fit_fan,  # noqa: E402
                                mm_per_px_from)

OUT_ROOT = record_ui.VIDEOS / "fan_fit"


class Grabber(Node):
    def __init__(self, topic: str, full_topic: str) -> None:
        super().__init__("fan_fit")
        self.bridge = CvBridge()
        self.frame = None                    # the first picture
        self.seen = None                     # the brightest value of every pixel so far
        self.count = 0
        self.full = None
        self.create_subscription(Image, topic, self._on_frame, qos_profile_sensor_data)
        # The whole screen is a 7 MB message; best effort drops its fragments on this
        # machine, so it is published and read reliably.
        self.create_subscription(Image, full_topic, self._on_full,
                                 QoSProfile(history=HistoryPolicy.KEEP_LAST, depth=1,
                                            reliability=ReliabilityPolicy.RELIABLE))
        # Atomically: the plain set_parameters service applies one parameter at a time
        # and the node validates the fan as a whole, so setting seven numbers one by one
        # had every one refused against the six still at zero.
        self.param_client = self.create_client(
            SetParametersAtomically, "/deepusnav_inference/set_parameters_atomically")

    def _on_frame(self, msg: Image) -> None:
        frame = self.bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")
        self.seen = brightest([frame] if self.seen is None else [self.seen, frame])
        self.count += 1
        if self.frame is None:
            self.frame = frame

    def _on_full(self, msg: Image) -> None:
        if self.full is None:
            self.full = self.bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")

    def apply(self, values: dict) -> str:
        if not self.param_client.wait_for_service(timeout_sec=3.0):
            return ("✗ inference node is not running; parameters not sent "
                    "(the yaml is printed, paste it by hand)")
        params = []
        for name, value in values.items():
            pv = ParameterValue()
            if isinstance(value, bool):
                pv.type, pv.bool_value = 1, value
            elif isinstance(value, list):
                pv.type, pv.double_array_value = 8, [float(v) for v in value]
            else:
                pv.type, pv.double_value = 3, float(value)
            params.append(Parameter(name=name, value=pv))
        future = self.param_client.call_async(
            SetParametersAtomically.Request(parameters=params))
        started = time.time()
        while not future.done() and time.time() - started < 5.0:
            time.sleep(0.05)
        if not future.done():
            return "✗ inference node did not answer"
        result = future.result().result
        return (f"✗ node refused: {result.reason}" if not result.successful else
                "✓ sent to the running inference node (belief window reset); "
                "the status line should show rectified")


def draw_overlay(bgr: np.ndarray, geometry, rectifier: FanRectifier | None) -> np.ndarray:
    out = bgr.copy()
    h, w = out.shape[:2]
    apex = (int(round(geometry.apex_x)), int(round(geometry.apex_y)))
    for radius, colour in ((geometry.face_radius_px, (0, 255, 0)),
                           (geometry.bottom_radius_px, (0, 200, 255))):
        if radius:
            cv2.circle(out, apex, int(round(radius)), colour, 1, lineType=cv2.LINE_AA)
    for sign in (-1, 1):
        ang = np.radians(sign * geometry.half_fov_deg)
        far = (int(round(geometry.apex_x + 3 * h * np.sin(ang))),
               int(round(geometry.apex_y + 3 * h * np.cos(ang))))
        cv2.line(out, apex, far, (255, 128, 0), 1, lineType=cv2.LINE_AA)
    if rectifier is not None:
        s, win = rectifier.mm_per_px, rectifier.window
        x0 = geometry.apex_x + (-win.width_mm / 2 + rectifier.lateral_offset_mm) / s
        y0 = geometry.apex_y + geometry.face_radius_px
        cv2.rectangle(out, (int(round(x0)), int(round(y0))),
                      (int(round(x0 + win.width_mm / s)), int(round(y0 + win.depth_mm / s))),
                      (255, 0, 255), 2)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--depth-cm", type=float, default=None,
                    help="the scanner's depth setting; pins mm/px from face arc to far arc")
    ap.add_argument("--probe-radius-mm", type=float, default=None,
                    help="the probe's curvature radius; checks the depth, or pins mm/px "
                         "from the face arc when no depth is given")
    ap.add_argument("--px-per-cm", type=float, default=None,
                    help="pixels between two centimetre ticks on screen.png; pins mm/px "
                         "without the fit, and the other two lengths then check the fit")
    ap.add_argument("--seconds", type=float, default=20.0,
                    help="how long to collect pictures while the probe moves")
    ap.add_argument("--lateral-offset-mm", type=float, default=0.0,
                    help="shift the window sideways (default centred on the fan)")
    ap.add_argument("--apply", action="store_true", help="set the running node's parameters")
    ap.add_argument("--topic", default="/frame_grabber/us_img",
                    help="the frame the inference node receives")
    ap.add_argument("--full-topic", default="/frame_grabber/screen")
    args = ap.parse_args()

    rclpy.init()
    node = Grabber(args.topic, args.full_topic)
    executor = SingleThreadedExecutor()
    executor.add_node(node)
    spinner = threading.Thread(target=executor.spin, daemon=True)
    spinner.start()
    try:
        deadline = time.time() + 15.0
        while node.frame is None and time.time() < deadline:
            time.sleep(0.1)
        if node.frame is None:
            print(f"✗ nothing on {args.topic} for 15 s -- is the launch running?")
            return 2
        print(f"  move the probe slowly for {args.seconds:.0f} s: every part of the sector has "
              "to light up once")
        time.sleep(max(args.seconds, 0.0))
        waited = time.time()                                # the full screen comes at 1 Hz
        while node.full is None and time.time() - waited < 3.0:
            time.sleep(0.1)
        seen, count = node.seen, node.count
        out_dir = OUT_ROOT / time.strftime("%Y%m%d_%H%M%S")
        out_dir.mkdir(parents=True, exist_ok=True)
        gray = cv2.cvtColor(node.frame, cv2.COLOR_BGR2GRAY)
        seen_gray = cv2.cvtColor(seen, cv2.COLOR_BGR2GRAY)
        cv2.imwrite(str(out_dir / "frame.png"), node.frame)
        cv2.imwrite(str(out_dir / "brightest.png"), seen)
        if node.full is not None:
            cv2.imwrite(str(out_dir / "screen.png"), node.full)
            print(f"  full screen saved (for reading the depth readout): {out_dir / 'screen.png'}")
        else:
            print(f"  (no full screen on {args.full_topic}; an older us_screen_pub does not "
                  "publish it, restarting the launch brings it)")

        try:
            g = fit_fan(seen_gray)
        except ValueError as exc:
            print(f"✗ could not fit the fan: {exc}")
            return 3
        print(f"\n  frame {gray.shape[1]}x{gray.shape[0]} px, brightest of {count} pictures")
        print(f"  apex ({g.apex_x:.1f}, {g.apex_y:.1f}) px   "
              f"face arc radius {g.face_radius_px:.1f} px   "
              f"half FOV {g.half_fov_deg:.1f}°   "
              + (f"far arc radius {g.bottom_radius_px:.1f} px "
                 f"(face to far arc {g.depth_px:.0f} px)"
                 if g.bottom_radius_px else "far arc not in the frame"))

        print("\n  assumed probe radius R →  mm/px   →  displayed depth   →  "
              "75×100 mm window in px")
        for R in (50.0, 55.0, 60.0, 65.0, 70.0):
            s = R / g.face_radius_px
            depth = f"{g.depth_px * s:6.1f} mm" if g.depth_px else "   ?    "
            print(f"     R={R:4.0f} mm     {s:.4f}       {depth}          "
                  f"{75 / s:5.0f} × {100 / s:5.0f} px")

        lengths = {"depth_mm": None if args.depth_cm is None else args.depth_cm * 10,
                   "probe_radius_mm": args.probe_radius_mm, "px_per_cm": args.px_per_cm}
        if all(v is None for v in lengths.values()):
            print("\n  Give --depth-cm and --probe-radius-mm to set the scale and to check it.")
            return 0
        try:
            s = mm_per_px_from(g, **lengths)
        except ValueError as exc:
            print(f"✗ {exc}\n  look at {out_dir / 'brightest.png'}, then fit again and move the "
                  "probe more (--seconds)")
            return 4
        if sum(v is not None for v in lengths.values()) < 2:
            print("  ⚠ only one length is given, so nothing checks the scale")
        rect = FanRectifier(g, s, lateral_offset_mm=args.lateral_offset_mm)
        window = rect.apply(gray)
        cov = rect.coverage(gray.shape)
        print(f"\n  scale {s:.4f} mm/px  → window 75×100 mm = {75 / s:.0f}×{100 / s:.0f} px, "
              f"the fan fills {cov:.0%} of the window")
        if g.depth_px and g.depth_px * s < 95:
            print(f"  ⚠ the displayed depth is only {g.depth_px * s:.0f} mm and the atlas "
                  "window is 100 mm deep: set the scanner depth to ≥10 cm and fit again")
        if cov < 0.6:
            print("  ⚠ fill below 60%: most of the window is black, and what the encoder "
                  "sees is far from the atlas")

        cv2.imwrite(str(out_dir / "overlay.png"), draw_overlay(seen, g, rect))
        cv2.imwrite(str(out_dir / "rectified.png"),
                    cv2.resize(window, (450, 600), interpolation=cv2.INTER_NEAREST))
        values = {"rectify_fan": True, **g.as_params(), "fan_mm_per_px": float(s),
                  "fan_lateral_offset_mm": float(args.lateral_offset_mm)}
        (out_dir / "fan.json").write_text(json.dumps(
            {"fit": values, "coverage": cov, "frame_px": [gray.shape[1], gray.shape[0]],
             "pictures": count, **lengths}, indent=2))
        print(f"\n  images: {out_dir / 'overlay.png'} (fit + window)  "
              f"{out_dir / 'rectified.png'} (what the encoder sees)")
        print("\n  for the deepusnav_inference section of config/deepusnav_console.yaml:")
        for k, v in values.items():
            print(f"    {k}: {json.dumps(v)}")
        if args.apply:
            print("\n  " + node.apply(values))
        else:
            print("\n  Add --apply to send these to the running node directly, without a restart.")
        return 0
    finally:
        executor.shutdown(timeout_sec=2.0)
        spinner.join(timeout=3.0)
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    sys.exit(main())

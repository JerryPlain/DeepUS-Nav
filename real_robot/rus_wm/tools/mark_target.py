"""Plant the truth: record where L4 is, in the robot's frame, by holding the probe over it.

The closed-loop metrics are distances from the probe to the target at every
step, and the simulator knows that distance.  The rig does not, unless it is told once:
put the probe on L4 by hand (the operator's own ultrasound reading of the phantom), run
this, and the robot's pose there becomes the target every later run is scored against.

    python mark_target.py                       # a second of poses, averaged
    python mark_target.py --note "L4, transverse, centred on the spinous process"

Writes recordings/target_pose.json.  auto_cli.py reads it when a run starts, records it
in the run's json, and logs the robot's pose at every tick so the run can be scored --
tools/evaluate.py, or automatically when the run ends.  Move the phantom and this is
stale: run it again.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import rclpy
from geometry_msgs.msg import PoseStamped
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy

sys.path.insert(0, str(Path(__file__).resolve().parent))
import record_ui  # noqa: E402

TARGET_PATH = record_ui.VIDEOS / "target_pose.json"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--note", default="", help="how the target was placed, for the record")
    ap.add_argument("--seconds", type=float, default=1.0, help="how long to average the pose")
    args = ap.parse_args()

    rclpy.init()
    node = rclpy.create_node("mark_target")
    got: list[tuple[np.ndarray, str]] = []
    node.create_subscription(
        PoseStamped, "/fr3/current_pose",
        lambda m: got.append((np.array([m.pose.position.x, m.pose.position.y,
                                        m.pose.position.z]) * 1000.0, m.header.frame_id)),
        QoSProfile(history=HistoryPolicy.KEEP_LAST, depth=10,
                   reliability=ReliabilityPolicy.BEST_EFFORT))
    try:
        started = time.time()
        while time.time() - started < 10.0 and (not got or time.time() - started < args.seconds):
            rclpy.spin_once(node, timeout_sec=0.1)
        if not got:
            print("✗ nothing on /fr3/current_pose for 10 s -- is the robot driver running?")
            return 2
        xyz = np.array([p for p, _ in got])
        mean, spread = xyz.mean(axis=0), xyz.std(axis=0)
        if spread.max() > 1.0:
            print(f"⚠ these {len(got)} poses differ by {spread.max():.1f} mm -- "
                  "is the arm still moving? It should be still while the target is marked.")
        previous = json.loads(TARGET_PATH.read_text()) if TARGET_PATH.exists() else None
        record = {"xyz_mm": [round(float(v), 2) for v in mean], "frame": got[0][1],
                  "samples": len(got), "spread_mm": [round(float(v), 2) for v in spread],
                  "marked": time.strftime("%Y-%m-%d %H:%M:%S"), "note": args.note,
                  "how": "robot pose with the probe held over L4 by the operator; runs are "
                         "scored on the in-plane distance of the probe to this point"}
        TARGET_PATH.parent.mkdir(parents=True, exist_ok=True)
        TARGET_PATH.write_text(json.dumps(record, indent=2, ensure_ascii=False))
        print(f"✓ target recorded: x={mean[0]:.1f} y={mean[1]:.1f} z={mean[2]:.1f} mm "
              f"({got[0][1]} frame, {len(got)} samples) → {TARGET_PATH}")
        if previous:
            d = np.linalg.norm(np.array(previous["xyz_mm"][:2]) - mean[:2])
            print(f"  the previously marked target is {d:.1f} mm from here "
                  f"({previous.get('marked')})")
        return 0
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    sys.exit(main())

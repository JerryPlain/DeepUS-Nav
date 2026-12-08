"""Live guidance back to the marked target, while the operator jogs by hand.

Read-only.  Prints, once a second, where the probe is against the target planted with
``mark_target.py``: the remaining distance, which way to jog and how far, and -- kept
visibly apart from it -- what the belief thinks, so the two are never confused while the
probe is being placed.

    python to_target.py                 # guidance to recordings/target_pose.json
    python to_target.py --within 5      # call it arrived inside 5 mm rather than 3

The two axis names are this rig's calibration: base X is lateral (across the spine),
base Y is cranio-caudal (along it). `axis_probe3.py` is what confirms that, and
`surface_lateral_mm` / `surface_cranio_caudal_mm` in the yaml is what asserts it.
"""
import argparse
import json
import sys
import threading
import time
from pathlib import Path

import numpy as np
import rclpy
import rclpy.signals
from geometry_msgs.msg import PoseStamped
from rclpy.executors import SingleThreadedExecutor
from rclpy.node import Node
from rclpy.qos import (DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy,
                       qos_profile_sensor_data)
from std_msgs.msg import String

sys.path.insert(0, str(Path(__file__).resolve().parent))
import record_ui  # noqa: E402

LATCHED = QoSProfile(history=HistoryPolicy.KEEP_LAST, depth=1,
                     reliability=ReliabilityPolicy.RELIABLE,
                     durability=DurabilityPolicy.TRANSIENT_LOCAL)


class Guide(Node):
    def __init__(self) -> None:
        super().__init__("to_target")
        self.pose: np.ndarray | None = None
        self.belief: dict | None = None
        self.create_subscription(PoseStamped, "/fr3/current_pose", self._on_pose,
                                 qos_profile_sensor_data)
        self.create_subscription(String, "/deepusnav/atlas/localisation", self._on_atlas,
                                 LATCHED)

    def _on_pose(self, m: PoseStamped) -> None:
        p = m.pose.position
        self.pose = np.array([p.x, p.y, p.z]) * 1000.0

    def _on_atlas(self, m: String) -> None:
        try:
            b = json.loads(m.data).get("belief")
        except json.JSONDecodeError:
            return
        if isinstance(b, dict) and b.get("status") == "ok":
            self.belief = b


def line(pose: np.ndarray, target: np.ndarray, belief: dict | None, within: float) -> str:
    d = pose - target
    flat = float(np.hypot(d[0], d[1]))
    moves = []
    for value, plus, minus in ((d[0], "+X", "−X"), (d[1], "+Y", "−Y")):
        if abs(value) > within:
            moves.append(f"{minus if value > 0 else plus} {abs(value):4.0f} mm")
    where = "  ".join(moves) if moves else "arrived ✓"
    belief_part = "  |  belief --"
    if belief is not None:
        belief_part = (f"  |  belief {belief['expected_goal_distance_mm']:5.1f} mm"
                       f"  entropy {belief['entropy_bits']:.2f}")
    return (f"  to L4 {flat:5.1f} mm  [lateral {d[0]:+6.1f}  along spine {d[1]:+6.1f}]   "
            f"jog: {where:<24}{belief_part}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--within", type=float, default=3.0,
                    help="how close counts as arrived, in mm (default 3)")
    ap.add_argument("--target", type=Path, default=record_ui.VIDEOS / "target_pose.json")
    args = ap.parse_args()
    if not args.target.exists():
        print(f"✗ no marked target {args.target} -- run mark_target.py first")
        return 2
    record = json.loads(args.target.read_text())
    target = np.asarray(record["xyz_mm"], dtype=float)

    rclpy.init(signal_handler_options=rclpy.signals.SignalHandlerOptions.NO)
    node = Guide()
    executor = SingleThreadedExecutor()
    executor.add_node(node)
    spinner = threading.Thread(target=executor.spin, daemon=True)
    spinner.start()
    print(f"  target: {record.get('note') or 'L4'} @ ({target[0]:.0f}, {target[1]:.0f}) mm, "
          f"marked {record.get('marked')}")
    print("  lateral = base X (across the spine)   along spine = base Y      Ctrl-C quits")
    print("  belief is the belief's own claim, not the truth -- "
          "place the probe by the numbers on the left\n")
    try:
        deadline, last = time.time() + 15.0, ""
        while True:
            if node.pose is None:
                if time.time() > deadline:
                    print("  ✗ nothing on /fr3/current_pose")
                    deadline = time.time() + 15.0
                time.sleep(0.3)
                continue
            text = line(node.pose, target, node.belief, args.within)
            if text != last:
                print(text, flush=True)
                last = text
            time.sleep(1.0)
    except KeyboardInterrupt:
        print()
    finally:
        executor.shutdown(timeout_sec=2.0)
        spinner.join(timeout=3.0)
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""Watch whether the belief follows the probe, while you move it by hand.

The open-loop check to run before trusting a closed-loop run.  The loop's position
estimate comes from image retrieval, not from dead reckoning, so if retrieval does not
track the probe then the direction to the target never changes and the loop walks in a
straight line until something stops it -- which is what run 20260921_1231 did for 47
steps.  Nothing here commands the robot: jog it from the console, read the numbers.

    python track_check.py

Move the probe a known distance along the spine and compare the columns:

    robot   +50.1 mm      what the arm actually did, from /fr3/current_pose
    belief  +12.0 mm      how far the belief's estimate of its own position moved
    should  +48.9 mm      how far it would have moved if retrieval tracked the probe
    tracking    24%       belief / should, along the direction the probe went

Tracking near 100% means the belief follows the probe and a closed-loop run is worth
doing.  Near zero means the estimate is not derived from where the probe is, and no
amount of tuning the loop will help.

``Enter`` re-zeroes the reference, so each hand jog can be read on its own; ``q`` quits.
"""
import json
import sys
import threading
import time
from pathlib import Path

import numpy as np
import rclpy
from geometry_msgs.msg import PoseStamped
from rclpy.executors import SingleThreadedExecutor
from rclpy.node import Node
from rcl_interfaces.srv import GetParameters
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
from std_msgs.msg import String

LATCHED = QoSProfile(history=HistoryPolicy.KEEP_LAST, depth=1,
                     reliability=ReliabilityPolicy.RELIABLE,
                     durability=DurabilityPolicy.TRANSIENT_LOCAL)
SENSOR = QoSProfile(history=HistoryPolicy.KEEP_LAST, depth=1,
                    reliability=ReliabilityPolicy.BEST_EFFORT)


class TrackCheck(Node):
    def __init__(self) -> None:
        super().__init__("track_check")
        self.pose_mm: np.ndarray | None = None
        self.A: np.ndarray | None = None          # anatomical mm -> canonical units
        #: Millimetres per canonical unit. It is in the atlas node's opening message and
        #: not in any message that carries a belief, and the topic is latched to depth 1,
        #: so a subscriber that joins later never sees it. Ask the node instead.
        self.scale: np.ndarray | None = None
        self.mark: tuple[np.ndarray, np.ndarray] | None = None   # (pose, belief offset)
        self.lines: list[str] = []
        self.create_subscription(String, "/deepusnav/atlas/localisation", self._on_atlas,
                                 LATCHED)
        self.create_subscription(PoseStamped, "/fr3/current_pose", self._on_pose, SENSOR)

    def load_scale(self) -> str:
        """Millimetres per canonical unit, from the target file the running node uses."""
        client = self.create_client(GetParameters, "/deepusnav_inference/get_parameters")
        if not client.wait_for_service(timeout_sec=5.0):
            return "✗ inference node is not running; cannot get atlas_target_path"
        future = client.call_async(GetParameters.Request(names=["atlas_target_path"]))
        started = time.time()
        while not future.done() and time.time() - started < 5.0:
            time.sleep(0.05)
        if not future.done() or not future.result().values:
            return "✗ inference node did not answer for atlas_target_path"
        path = Path(future.result().values[0].string_value).expanduser()
        try:
            self.scale = np.asarray(json.loads(path.read_text())["scale_mm_per_unit"],
                                    dtype=float)
        except (OSError, KeyError, ValueError, TypeError) as exc:
            return f"✗ cannot read {path.name}: {exc}"
        return f"✓ scale {self.scale.round(1)} mm/unit  ({path.name})"

    def _on_pose(self, msg: PoseStamped) -> None:
        p = msg.pose.position
        self.pose_mm = np.array([p.x, p.y, p.z]) * 1000.0

    def _load_A(self, path: str) -> None:
        """The population frame's linear map, from the file the message names."""
        if self.A is not None:
            return
        try:
            self.A = np.asarray(json.loads(Path(path).read_text())["A"], dtype=float)
        except (OSError, KeyError, ValueError, TypeError) as exc:
            self.lines.append(f"  ✗ cannot read population_frame ({exc}); showing only how "
                              "the belief moved, not how far it should have")
            self.A = np.zeros((3, 3))             # marks it as tried and unusable

    def _on_atlas(self, msg: String) -> None:
        try:
            result = json.loads(msg.data)
        except json.JSONDecodeError:
            return
        belief = result.get("belief")
        if not isinstance(belief, dict):
            # The node's opening message, which is what a latched topic hands a late
            # subscriber until inference actually starts ticking.
            self.lines.append("  inference has no results yet -- "
                              "click Start inference on the console")
            return
        if belief.get("status") != "ok":
            self.lines.append(f"  belief unavailable: {belief.get('status')}")
            return
        if self.pose_mm is None:
            self.lines.append("  no robot pose received yet (/fr3/current_pose)")
            return
        offset = np.asarray(belief["mean_offset_to_target_mm"], dtype=float)
        W = np.asarray(belief["world_to_anatomical"], dtype=float)
        self._load_A(str(belief.get("population_frame", "")))
        pose = self.pose_mm.copy()

        if self.mark is None:
            self.mark = (pose, offset)
            self.lines.append(f"  ▸ reference set. Expected distance "
                              f"{belief['expected_goal_distance_mm']:.1f} mm, entropy "
                              f"{belief['entropy_bits']:.2f} bits. Now jog the probe by hand.")
            return

        pose0, offset0 = self.mark
        moved = pose - pose0                       # base frame mm
        belief_moved = offset - offset0            # anatomical mm
        # If retrieval tracked the probe, the estimate would move by the probe's own
        # displacement carried into the canonical frame: the same arithmetic the belief's
        # own odometry uses, A @ (world_to_anatomical @ dworld), scaled to mm.
        should = ((self.A @ (W @ moved)) * self.scale
                  if np.any(self.A) and self.scale is not None else None)
        line = (f"  robot |{np.linalg.norm(moved):6.1f}| mm [{moved[0]:+6.1f}{moved[1]:+6.1f}"
                f"{moved[2]:+6.1f}]   belief |{np.linalg.norm(belief_moved):6.1f}| mm "
                f"[{belief_moved[0]:+6.1f}{belief_moved[1]:+6.1f}{belief_moved[2]:+6.1f}]")
        if should is not None and np.linalg.norm(should) > 1.0:
            ratio = float(belief_moved @ should / (should @ should))
            line += (f"   should |{np.linalg.norm(should):6.1f}| mm   tracking {100 * ratio:5.0f}%")
        elif should is not None:
            line += "   (barely moved yet)"
        line += (f"   cost {belief['expected_goal_distance_mm']:5.1f}"
                 f"  entropy {belief['entropy_bits']:.2f}")
        self.lines.append(line)

    def drain(self) -> None:
        while self.lines:
            print(self.lines.pop(0), flush=True)


def main() -> int:
    rclpy.init()
    node = TrackCheck()
    executor = SingleThreadedExecutor()
    executor.add_node(node)
    spinner = threading.Thread(target=executor.spin, daemon=True)
    spinner.start()
    print("  does the belief follow the probe -- read-only, never commands the robot")
    print("    robot     how far the probe actually moved (/fr3/current_pose)")
    print("    belief    how far the belief's estimate of its own position moved")
    print("    should    how far it should have moved if retrieval tracked the probe")
    print("    tracking  belief/should, along the direction the probe went. "
          "Only near 100% is a closed-loop run worth doing")
    print("\n  " + node.load_scale())
    print("  Enter = reset the reference (press it before each hand jog)     q = quit\n")
    stop = threading.Event()

    def read_keys() -> None:
        for raw in sys.stdin:
            if raw.strip().lower() == "q":
                stop.set()
                return
            node.mark = None
            print("  ▸ resetting the reference on the next tick ...", flush=True)

    threading.Thread(target=read_keys, daemon=True).start()
    try:
        deadline = time.time() + 15.0
        while not stop.is_set():
            node.drain()
            if node.mark is None and node.pose_mm is None and time.time() > deadline:
                print("  ✗ no pose or atlas result for 15 s -- is the launch running? "
                      "Was Start inference clicked?")
                deadline = time.time() + 15.0
            time.sleep(0.2)
    except KeyboardInterrupt:
        print()
    finally:
        node.drain()
        executor.shutdown(timeout_sec=2.0)
        spinner.join(timeout=3.0)
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
    return 0


if __name__ == "__main__":
    sys.exit(main())

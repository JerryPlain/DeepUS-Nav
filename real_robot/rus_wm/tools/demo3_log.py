"""Demo 3 trace: what the planner proposed, what the operator sent, what the cost did.

Appends one row per inference tick to a CSV and prints a running summary, so the
convergence question -- does the expected cost fall step over step -- is answered from a
file rather than from memory.  Accepted jogs are logged as they happen, so a proposal
and the click that followed it sit next to each other.

    python demo3_log.py run01          # writes demo3_run01.csv; Ctrl-C to stop
"""
import csv
import json
import sys
import time

import rclpy
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
from std_msgs.msg import String

TAG = sys.argv[1] if len(sys.argv) > 1 else time.strftime("%H%M%S")
OUT = f"demo3_{TAG}.csv"

rclpy.init()
node = rclpy.create_node("demo3_log")
latched = QoSProfile(history=HistoryPolicy.KEEP_LAST, depth=1,
                     reliability=ReliabilityPolicy.RELIABLE,
                     durability=DurabilityPolicy.TRANSIENT_LOCAL)
f = open(OUT, "w", newline="")
w = csv.writer(f)
w.writerow(["t", "kind", "expected_mm", "plan_after_mm", "prop_x", "prop_y", "prop_z",
            "entropy_bits", "frames", "single_frame_mm", "jog_reason", "jog_step_mm"])
t0 = time.time()
costs = []


def on_atlas(m):
    try:
        d = json.loads(m.data)
    except json.JSONDecodeError:
        return
    if d.get("status") != "ok":
        return
    b, p = d.get("belief") or {}, d.get("plan") or {}
    if b.get("status") == "unavailable":
        print(f"  {time.time()-t0:6.1f}s  NO POSE -- belief off, single-frame "
              f"{d.get('expected_goal_distance_mm', float('nan')):.1f} mm", flush=True)
        return
    exp = b.get("expected_goal_distance_mm")
    if exp is None:
        return
    costs.append(exp)
    disp = p.get("displacement_mm", [None, None, None])
    w.writerow([f"{time.time()-t0:.2f}", "tick", f"{exp:.2f}",
                f"{p.get('expected_goal_distance_mm', float('nan')):.2f}",
                *[f"{v:.2f}" if v is not None else "" for v in disp],
                f"{b.get('entropy_bits', float('nan')):.2f}", b.get("belief_frames", ""),
                f"{d.get('expected_goal_distance_mm', float('nan')):.2f}", "", ""])
    f.flush()
    trend = ""
    if len(costs) >= 6:
        trend = f"   last 5 steps: {costs[-6]:.0f} -> {costs[-1]:.0f} mm"
    print(f"  {time.time()-t0:6.1f}s  cost {exp:6.1f} mm   propose "
          f"X{disp[0]:+5.1f} Y{disp[1]:+5.1f} Z{disp[2]:+5.1f}   "
          f"{b.get('belief_frames','?')}f {b.get('entropy_bits', 0):.1f}bit{trend}", flush=True)


def on_jog(m):
    try:
        d = json.loads(m.data)
    except json.JSONDecodeError:
        return
    ok = d.get("accepted")
    w.writerow([f"{time.time()-t0:.2f}", "jog_ok" if ok else "jog_rej", "", "", "", "", "",
                "", "", "", d.get("reason", ""), d.get("step_mm", "")])
    f.flush()
    print(f"  {time.time()-t0:6.1f}s  {'JOG ' if ok else 'REJECTED'} {d.get('reason','')}"
          + (f"  {d.get('step_mm')} mm" if ok else ""), flush=True)


node.create_subscription(String, "/deepusnav/atlas/localisation", on_atlas, latched)
node.create_subscription(String, "/deepusnav/operator/jog_status", on_jog, 10)
print(f"\n  logging to {OUT}   Ctrl-C to stop\n", flush=True)
try:
    rclpy.spin(node)
except KeyboardInterrupt:
    pass
finally:
    f.close()
    if rclpy.ok():           # rclpy's own SIGINT handler may already have shut the context
        rclpy.shutdown()
    if len(costs) >= 2:
        print(f"\n  {len(costs)} ticks   start {costs[0]:.1f} mm -> end {costs[-1]:.1f} mm   "
              f"min {min(costs):.1f} mm")

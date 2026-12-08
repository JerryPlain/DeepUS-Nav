"""Per-jog image response, for discrete jog steps.

The earlier version compared consecutive frames and took a median, which measures the
stationary time between jogs and misses the jumps; a jump of forty pixels was then
dropped by a guard meant for tracking failures. This one segments the pose trajectory
into stationary plateaus -- the robot is still between jogs -- takes one representative
frame per plateau, and compares consecutive plateaus on the central anatomy region only,
so the static probe-face arc and the sector borders cannot vote.

For each jog step it reports the robot displacement, the in-plane image shift and the
correlation between the two plateau frames:

    in-plane      : shift grows with the step (~8 px per mm here), correlation holds
    out-of-plane  : shift stays small, correlation drops with every step

    python axis_probe3.py +Y 25
"""
import sys
import time

import numpy as np
import rclpy
from cv_bridge import CvBridge
from geometry_msgs.msg import PoseStamped
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image

AXIS = sys.argv[1] if len(sys.argv) > 1 else "?"
SECONDS = float(sys.argv[2]) if len(sys.argv) > 2 else 25.0
R0, R1, C0, C1 = 120, 520, 120, 480          # central anatomy, no arc, no borders


def shift_between(a, b):
    win = np.outer(np.hanning(a.shape[0]), np.hanning(a.shape[1]))
    fa, fb = np.fft.rfft2(a * win), np.fft.rfft2(b * win)
    c = fa * np.conj(fb)
    c /= np.maximum(np.abs(c), 1e-12)
    r = np.fft.irfft2(c, s=a.shape)
    iy, ix = np.unravel_index(int(r.argmax()), r.shape)
    dy = iy - a.shape[0] if iy > a.shape[0] // 2 else iy
    dx = ix - a.shape[1] if ix > a.shape[1] // 2 else ix
    return float(dx), float(dy), float(r.max())


def corr(a, b):
    x, y = a.ravel() - a.mean(), b.ravel() - b.mean()
    return float(x @ y / (np.linalg.norm(x) * np.linalg.norm(y) + 1e-12))


rclpy.init()
node = rclpy.create_node("axis_probe3")
bridge = CvBridge()
frames, poses = [], []          # (t, image) and (t, xyz_mm)
node.create_subscription(
    Image, "/frame_grabber/us_img",
    lambda m: frames.append((time.monotonic(),
                             bridge.imgmsg_to_cv2(m, desired_encoding="mono8").astype(np.float32))),
    qos_profile_sensor_data)
node.create_subscription(
    PoseStamped, "/fr3/current_pose",
    lambda m: poses.append((time.monotonic(),
                            np.array([m.pose.position.x, m.pose.position.y,
                                      m.pose.position.z]) * 1000.0)),
    qos_profile_sensor_data)

print("  checking inputs ...", flush=True)
t0 = time.time()
while (len(frames) < 10 or len(poses) < 20) and time.time() - t0 < 8:
    rclpy.spin_once(node, timeout_sec=0.2)
if len(frames) < 10 or len(poses) < 20:
    raise SystemExit("  the ultrasound stream or the pose is not running")
if float(frames[-1][1].mean()) < 15:
    raise SystemExit("  the image is almost entirely black; the probe is not in contact")
for k in (3, 2, 1):
    print(f"  {k} ...", flush=True)
    t1 = time.time()
    while time.time() - t1 < 1.0:
        rclpy.spin_once(node, timeout_sec=0.05)
frames.clear(); poses.clear()
print(f"\n  >>> jog {AXIS} in one direction only, 4-5 times, pausing 1-2 s between jogs, "
      "then stop <<<\n", flush=True)
t0 = time.time(); last = 0.0
while time.time() - t0 < SECONDS:
    rclpy.spin_once(node, timeout_sec=0.2)
    e = time.time() - t0
    if e - last >= 3.0:
        last = e
        moved = np.linalg.norm(poses[-1][1] - poses[0][1]) if len(poses) > 1 else 0.0
        print(f"      {e:.0f}s   moved {moved:5.1f} mm", flush=True)
rclpy.shutdown()

# ---- plateaus: runs of >= 0.4 s in which the pose moves < 0.3 mm ----
pt = np.array([t for t, _ in poses]); px = np.stack([q for _, q in poses])
plateaus = []
i = 0
while i < len(pt):
    j = i
    while j + 1 < len(pt) and np.linalg.norm(px[j + 1] - px[i]) < 0.3:
        j += 1
    if pt[j] - pt[i] >= 0.4:
        plateaus.append((pt[i], pt[j], px[i:j + 1].mean(0)))
    i = j + 1
if len(plateaus) < 2:
    raise SystemExit("  only one stationary plateau found -- no jog, or no pause between jogs")

def frame_in(t_a, t_b):
    inside = [im for t, im in frames if t_a + 0.15 <= t <= t_b - 0.05]
    return inside[len(inside) // 2] if inside else None

rows = []
for (a0, a1, pa), (b0, b1, pb) in zip(plateaus[:-1], plateaus[1:]):
    fa, fb = frame_in(a0, a1), frame_in(b0, b1)
    if fa is None or fb is None:
        continue
    A, B = fa[R0:R1, C0:C1], fb[R0:R1, C0:C1]
    dx, dy, peak = shift_between(A, B)
    rows.append((pb - pa, dx, dy, corr(A, B), peak))

print(f"\n  found {len(plateaus)} stationary plateaus, {len(rows)} comparable steps\n")
print(f"  {'step':>4}  {'robot dX  dY  dZ [mm]':>24}   {'img dx':>7} {'dy':>6}   {'corr':>6}  {'peak':>5}")
for k, (d, dx, dy, c, pk) in enumerate(rows, 1):
    print(f"  {k:>4}  {d[0]:+7.2f} {d[1]:+6.2f} {d[2]:+6.2f}      {dx:+7.1f} {dy:+6.1f}   {c:+.3f}  {pk:.3f}")

if not rows:
    raise SystemExit("  no comparable steps")
# Only steps in which the robot actually moved, and a shift only counts when the phase
# correlation found a coherent peak: on the +Y run every moving step had a peak of 0.02
# against 0.22 for the one stationary step, so its "shifts" of +53, +9, 0, 0, -36 px
# were noise that averaged to a plausible-looking 3 px/mm and got the run mislabelled.
moving = [r for r in rows if np.linalg.norm(r[0]) > 1.0]
if not moving:
    raise SystemExit("  the robot did not actually move in any step")
steps_mm = np.array([np.linalg.norm(r[0]) for r in moving])
peaks = np.array([r[4] for r in moving])
coherent = peaks > 0.08
shifts = np.array([abs(r[1]) if ok else 0.0 for r, ok in zip(moving, coherent)])
corrs = np.array([r[3] for r in moving])
px_per_mm = float((shifts / np.maximum(steps_mm, 1e-6)).mean())
print(f"\n  steps with real motion: {len(moving)}   "
      f"of these, with a coherent phase-correlation shift: {int(coherent.sum())}")
print(f"  per-step mean: robot {steps_mm.mean():.1f} mm   "
      f"coherent image shift {shifts.mean():.1f} px "
      f"({px_per_mm:.1f} px/mm)   corr {corrs.mean():+.3f}   peak {peaks.mean():.3f}")

total = plateaus[-1][2] - plateaus[0][2]
dist = float(np.linalg.norm(total))
print(f"  total travel: X {total[0]:+.1f}  Y {total[1]:+.1f}  Z {total[2]:+.1f}   |{dist:.1f} mm|")
print()
if coherent.mean() >= 0.5 and px_per_mm > 3.0:
    print(f"  >>> IN-PLANE — base {AXIS} lies in the imaging plane "
          "= anatomical [left-right] direction")
elif coherent.mean() < 0.5 and corrs.mean() < 0.85:
    print(f"  >>> OUT-OF-PLANE — base {AXIS} is normal to the imaging plane "
          "= anatomical [cranio-caudal] direction")
    print(f"      (each step changes the image content instead of shifting it: "
          f"correlation drops to {corrs.mean():.2f}, peak only {peaks.mean():.2f})")
elif corrs.mean() >= 0.85:
    print(f"  >>> the image barely changed -- {AXIS} may be the pressing (depth) direction, "
          "or the probe is not in contact")
else:
    print(f"  >>> mixed -- some steps shift coherently, others change slice; "
          "the phantom may be oblique to the base axes")
print(f"\n  calibration column ({1.5} mm per index step): "
      f"[{total[0]/dist*1.5:+.4f}, {total[1]/dist*1.5:+.4f}, {total[2]/dist*1.5:+.4f}]")

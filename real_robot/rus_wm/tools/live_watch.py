"""Live: what the robot did and what the image did, side by side, once a second.

Batch measurements kept disagreeing with the robot's own encoders -- 36 mm of travel and
no image response -- and a batch cannot tell you *when* the two parted company.  This
prints both continuously so a deliberate motion can be watched as it happens.

  moved     robot displacement since the previous line, from the pose
  shift     in-plane image translation over the same second, phase correlation
  corr      correlation with the previous second's frame; a drop is out-of-plane motion
  bright    mean grey level; it collapses when the probe leaves the phantom

Ctrl-C to stop.
"""
import time

import numpy as np
import rclpy
from cv_bridge import CvBridge
from geometry_msgs.msg import PoseStamped
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image


def shift_between(a, b):
    win = np.outer(np.hanning(a.shape[0]), np.hanning(a.shape[1]))
    fa, fb = np.fft.rfft2(a * win), np.fft.rfft2(b * win)
    c = fa * np.conj(fb)
    c /= np.maximum(np.abs(c), 1e-12)
    r = np.fft.irfft2(c, s=a.shape)
    iy, ix = np.unravel_index(int(r.argmax()), r.shape)
    dy = iy - a.shape[0] if iy > a.shape[0] // 2 else iy
    dx = ix - a.shape[1] if ix > a.shape[1] // 2 else ix
    return float(dx), float(dy)


def corr(a, b):
    x, y = a.ravel() - a.mean(), b.ravel() - b.mean()
    return float(x @ y / (np.linalg.norm(x) * np.linalg.norm(y) + 1e-12))


rclpy.init()
node = rclpy.create_node("live_watch")
bridge = CvBridge()
state = {"img": None, "pose": None}
node.create_subscription(
    Image, "/frame_grabber/us_img",
    lambda m: state.__setitem__("img", bridge.imgmsg_to_cv2(m, desired_encoding="mono8").astype(np.float32)),
    qos_profile_sensor_data)
node.create_subscription(
    PoseStamped, "/fr3/current_pose",
    lambda m: state.__setitem__("pose", np.array([m.pose.position.x, m.pose.position.y,
                                                  m.pose.position.z]) * 1000.0),
    qos_profile_sensor_data)

print("\n  Jog freely or push by hand, and watch whether both sides respond together. "
      "Ctrl-C stops.\n")
print(f"  {'robot moved':>26}   {'image shift':>16}   {'corr':>6}  {'bright':>6}")
print(f"  {'dX     dY     dZ    |d|':>26}   {'dx      dy':>16}")
prev_img = prev_pose = None
try:
    while rclpy.ok():
        t0 = time.time()
        while time.time() - t0 < 1.0:
            rclpy.spin_once(node, timeout_sec=0.05)
        img, pose = state["img"], state["pose"]
        if img is None or pose is None:
            print("  waiting for input ...", flush=True); continue
        if prev_img is None:
            prev_img, prev_pose = img, pose; continue
        d = pose - prev_pose
        dx, dy = shift_between(prev_img, img)
        c = corr(prev_img, img)
        flag = ""
        if np.linalg.norm(d) > 2.0 and abs(dx) < 5 and c > 0.95:
            flag = "  <<< robot moved but the image did not respond"
        elif np.linalg.norm(d) < 0.5 and abs(dx) > 10:
            flag = "  <<< image moved but the robot did not"
        print(f"  {d[0]:+6.2f} {d[1]:+6.2f} {d[2]:+6.2f} {np.linalg.norm(d):6.2f}   "
              f"{dx:+7.1f} {dy:+7.1f}   {c:+.3f}  {img.mean():6.1f}{flag}", flush=True)
        prev_img, prev_pose = img, pose
except KeyboardInterrupt:
    pass
finally:
    rclpy.shutdown()

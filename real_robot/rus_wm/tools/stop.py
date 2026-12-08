"""Disarm the auto-jog loop, from any terminal, as fast as ROS allows.

The loop can already be stopped from `auto_cli.py` (any key in the live view) and by the
console's STOP MOTION button. This is the third way: a terminal that is not the one
running the CLI, for when that terminal is buried or busy. It does one thing and prints
what happened.

    python stop.py

Worth knowing about the three: STOP MOTION acts on the controller and stops motion
already in flight; this and the CLI stop the loop from issuing the *next* jog, which
leaves at most one step in progress. For an emergency, use the console button or the
robot's own e-stop.
"""
import sys
import time

import rclpy
from std_srvs.srv import SetBool


def main() -> int:
    rclpy.init()
    node = rclpy.create_node("auto_stop")
    client = node.create_client(SetBool, "/deepusnav/auto/set_armed")
    try:
        if not client.wait_for_service(timeout_sec=3.0):
            print("✗ auto-jog node is not running (was the launch started?)")
            return 2
        future = client.call_async(SetBool.Request(data=False))
        started = time.time()
        while not future.done() and time.time() - started < 5.0:
            rclpy.spin_once(node, timeout_sec=0.1)
        if not future.done():
            print("✗ the service did not respond -- use STOP MOTION on the console")
            return 3
        result = future.result()
        print(("✓ stopped: " if result.success else "✗ ") + result.message
              + f"   ({time.time() - started:.2f} s)")
        return 0 if result.success else 1
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    sys.exit(main())

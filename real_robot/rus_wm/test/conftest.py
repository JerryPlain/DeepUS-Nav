"""Let `pytest` run off the robot.

Half of this suite is pure Python -- the planners, the metrics, the rectifier's geometry,
the reference-drift check -- and runs anywhere. The other half imports ROS 2, OpenCV or the
`ament` linters, which exist only in a sourced workspace. Without this file those modules
fail at collection on a laptop, which looks like a broken repository rather than a missing
`source install/setup.bash`. Each one is skipped when what it needs is absent; in the
workspace, where everything is importable, nothing here changes what runs.
"""

from __future__ import annotations

import importlib.util

#: test module -> the import that decides whether it can run at all
REQUIRES = {
    "test_auto_jog.py": "geometry_msgs",
    "test_copyright.py": "ament_copyright",
    "test_fan_rectify.py": "cv2",
    "test_flake8.py": "ament_flake8",
    "test_jog_adapter.py": "rclpy",
    "test_pep257.py": "ament_pep257",
    "test_pose_freshness.py": "cv_bridge",
    "test_pose_throttle.py": "geometry_msgs",
    "test_us_screen_pub.py": "ament_index_python",
}


def _missing(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is None
    except (ImportError, ValueError):
        return True


collect_ignore = [module for module, needed in REQUIRES.items() if _missing(needed)]

# Real robot

The ROS 2 package that ran both controllers on a Franka Research 3, and the two runs it
recorded. **The walkthrough is [`docs/deployment.md`](../docs/deployment.md)**: the rig, the
software, calibration, a session step by step, and how a run is scored.

| | |
|---|---|
| [`rus_wm/`](rus_wm) | ROS 2 Jazzy package: operator console, guarded inference worker, closed-loop driver, jog adapter, and the operator tools in [`rus_wm/tools/`](rus_wm/tools) |
| [`runs/`](runs) | the two closed-loop runs of 2026-09-21: per-tick logs, the configuration in effect, figures |

## Recordings

A phone filmed the arm and the scanner during each run. The two videos (25 MB, video only)
are a release asset rather than repository files:

```bash
real_robot/runs/fetch_media.sh          # downloads them next to the logs
```

## Tests

```bash
cd real_robot/rus_wm && PYTHONPATH=. pytest test -q
```

The modules that need ROS 2, OpenCV or the `ament` linters are skipped when those are
missing (`test/conftest.py`); everything else runs with numpy, scipy and torch. In a sourced
workspace, `colcon test --packages-select rus_wm` runs all of them, including the `ament`
copyright, flake8 and pep257 checks.

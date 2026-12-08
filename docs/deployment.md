# Real-robot deployment

Both controllers were trained only on simulated ultrasound and moved **unchanged** to a
Franka Research 3 with a convex probe over a lumbar spine phantom. This page describes the
rig, the software that ran them, how a session is calibrated and run, and how a run is
scored. The code is the ROS 2 Jazzy package [`real_robot/rus_wm`](../real_robot/rus_wm);
the two recorded runs are in [`real_robot/runs`](../real_robot/runs).

<p align="center"><img src="assets/real_robot.png" width="100%" alt="The rig and the two runs"/></p>

## The rig

| | |
|---|---|
| Robot | Franka Research 3; a real-time PC (Ubuntu 22.04) runs the 1 kHz FCI loop, the target-pose controller, joint limits and watchdogs |
| Probe and scanner | a convex probe on a Siemens ACUSON Juniper; the scanner's display is captured with a video grabber |
| Phantom | a lumbar spine phantom in a water tank |
| Inference | an NVIDIA Jetson (Ubuntu 24.04, ROS 2 Jazzy): image capture, the operator console, model inference, logging |
| Link | the robot PC's ROS 2 graph bridged with `zenoh-bridge-ros2dds`, one `ROS_DOMAIN_ID` on both machines |

The Jetson never closes a fast loop. It asks the robot PC for one small, validated
Cartesian step at a time; interpolation, contact force and every hard limit stay on the
real-time side.

```mermaid
flowchart LR
    subgraph RT["Robot PC, real time"]
        FCI["FR3 · 1 kHz FCI<br/>pose controller, limits, watchdogs"]
    end
    subgraph J["Jetson, ROS 2 Jazzy"]
        CAP["us_screen_pub<br/>screen capture, crop"] --> INF["deepusnav_inference<br/>rectify · encode · plan"]
        INF --> AUTO["deepusnav_auto_jog<br/>budgets, stop rules"]
        AUTO --> JOG["deepusnav_jog_adapter<br/>guards, base frame"]
        CON["deepusnav_console<br/>live image, belief, STOP"]
    end
    US["ACUSON Juniper"] -->|video| CAP
    JOG -->|"target pose"| FCI
    FCI -->|"pose 100 Hz"| INF
    INF --> CON
```

## Software

| Node (`rus_wm/rus_wm/`) | Role |
|---|---|
| `us_screen_pub.py` | grabs the scanner's display, crops the image region (convex: x 520–1400, y 180–840 of a 1920 × 1200 frame), publishes `/frame_grabber/us_img`; warns when the picture freezes |
| `fan_rectify.py` | resamples the convex sector into the simulator's linear-array window (below) |
| `deepusnav_inference.py` | the guarded inference worker: model profiles, the representative atlas, the world-model planner; publishes the proposed action and a JSON status on `/deepusnav/atlas/localisation` |
| `atlas_runtime.py` | the representative atlas outside ROS: metric head, 90,800-frame bank, three-frame belief, CEM |
| `wm_planner.py` | the world-model route: appearance goal, CEM or the one-step greedy variant |
| `surface_motion.py` | maps a policy action to a displacement in the robot base frame |
| `auto_jog.py` | the closed loop: arms, paces, applies budgets and stop rules, publishes one jog per step |
| `jog_adapter.py` | validates each jog and turns it into an absolute target pose for the controller |
| `deepusnav_console.py` | the Qt operator console: live and rectified image, robot state, belief, STOP MOTION |
| `run_metrics.py` | scores a recorded run against the hand-marked target |

Operator tools (`rus_wm/tools/`) cover calibration, the autonomous-run driver, recording
and plotting; [`tools/README.md`](../real_robot/rus_wm/tools/README.md) lists each one.

### From a convex sector to the atlas's window

The atlas was built on SonoGym's linear array: 150 × 200 pixels at 0.5 mm, 75 mm by 100 mm,
the transducer face along the top row. The scanner shows a convex sector instead. Its
display is already scan-converted, so every pixel inside the sector is a Cartesian
position in the tissue, and a 75 × 100 mm rectangle hanging from the centre of the face arc
is what a linear array on that skin point would have imaged. `fan_fit.py` fits the sector
on the live picture (largest bright blob, a line fit to each radial edge, the apex where
they meet, face and far arcs as median radii) and pins the scale from the probe radius or
the scanner depth. `FanRectifier` then remaps every frame with one `cv2.remap`:

```math
x = \Big(i - \tfrac{W}{2} + \tfrac12\Big)\,p,\qquad z = \Big(j + \tfrac12\Big)\,p,\qquad p = 0.5\ \mathrm{mm}
```

for output column $`i`$ and row $`j`$, with pixels outside the sector set to zero. On this rig
the fit gave a 60 mm face radius and 0.199 mm per display pixel at 10 cm depth. Speckle
statistics, the resolution a curved array loses with depth and oblique reflections at the
fan's edges are not corrected.

### Model profiles

Selected at launch, before PyTorch loads, so unused models take no GPU memory.

| `model:=` | World model | Representative atlas |
|---|---|---|
| `atlas` (default) | — | yes, and it drives |
| `vjepa` | `vjepa2_dino_wm_main.pt` (V-JEPA 2 + DINO-WM) | — |
| `dino` | `dinov2_dino_wm_main.pt` (DINOv2 + DINO-WM) | — |
| `vjepa_atlas`, `dino_atlas` | as above | yes; the atlas drives, the world model only proposes |
| `custom` | `checkpoint_path` | `atlas_enabled` in the yaml |

The world-model route's appearance goal is pooled V-JEPA 2 features, so it runs with
`model:=vjepa`; the node refuses the DINOv2 profile with that goal at start-up.

### From an action to a robot step

The policy's action $`a \in [-1, 1]^3`$ becomes a surface step exactly as in simulation,
clipped to 3 mm per axis. `surface_motion.py` maps the two surface axes through the
calibrated basis (lateral and cranio-caudal directions in the base frame, measured on the
rig), and `auto_jog.py` publishes the in-plane translation as one jog in `fr3_link0`. The
rotation $`\Delta\alpha`$ is planned but not commanded, and no depth component is sent: the
probe slides in the calibrated plane at constant height.

Every jog passes the adapter's guards before anything moves: a fresh pose (≤ 0.5 s) and a
fresh command (≤ 0.5 s), at least 0.15 s since the last accepted jog, a finite step of at
most 50 mm, a known frame, a workspace box, and a controller that is actually subscribed.
A rejection publishes nothing. The loop itself stops on its step budget (60) or travel
budget (300 mm), three rejected or unfollowed jogs, a plan with a depth component, or a
sustained rise in the atlas's own expected cost; past 25 mm from the arming line it stops
moving further outward laterally.

## Running a session

Build the package in a ROS 2 Jazzy workspace and point it at this checkout, which holds the
checkpoints:

```bash
ln -s /path/to/DeepUS-Nav/real_robot/rus_wm ~/ros2_ws/src/rus_wm
cd ~/ros2_ws && colcon build --symlink-install --packages-select rus_wm
source install/setup.bash
export DEEPUSNAV_ROOT=/path/to/DeepUS-Nav           # checkpoints/robot/ lives here
ros2 launch rus_wm deepusnav_console.launch.py model:=atlas
```

The inference process also needs PyTorch and `src/deepusnav` importable, and the encoder
weights already on disk (`scripts/data/fetch_encoders.py`); it never downloads during an
experiment. Then, in order:

1. **Bridge the robot PC** (`rus_wm/notes/command.md`) and check that the image, the pose
   and the wrench stream in the console.
2. **Calibrate the surface axes.** `python tools/axis_probe3.py +Y 25` jogs one base axis
   while watching the image and reports whether it moves the picture laterally or along
   the spine; repeat for `+X`. Enter the result as `surface_lateral_mm` and
   `surface_cranio_caudal_mm` in `config/deepusnav_console.yaml`.
3. **Fit the fan.** Set the scanner depth to at least 10 cm, then
   `python tools/fan_fit.py --probe-radius-mm 60 --apply`. The console shows the rectified
   picture beside the raw one.
4. **Check tracking.** `python tools/track_check.py` while jogging by hand: the belief must
   follow the probe before a closed-loop run is worth starting.
5. **Mark the target.** Hold the probe over L4 by hand and run
   `python tools/mark_target.py --note "..."`; it averages one second of poses into
   `recordings/target_pose.json`. Every run is scored against this pose.
6. **Set the start.** Move away from the target along the spine (`tools/to_target.py`
   guides the hand jog); the lateral offset at arming is the operator's.
7. **Run.** Start inference in the console, then `python tools/auto_cli.py run` and press
   `a`. The console is screen-recorded with a JSON sidecar of every setting in effect.
   **STOP MOTION**, any key in the live view or `python tools/stop.py` ends the run.

A run writes `<date>__<profile>__<planner>__step<mm>_int<s>__<tag>.{mp4,json,csv}`. The CSV
has one row per control tick (cost, proposal, pose, error); `tools/evaluate.py` scores every
run and `tools/plot_run.py` draws it.

## How a run is scored

The error is measured in the phantom's surface plane, against the hand-marked target:

```math
e = (p_{xy} - t_{xy}),\qquad \text{along the spine} = |e \cdot \hat c|,\qquad \text{lateral} = e \cdot \hat\ell
```

with $`\hat c`$ and $`\hat\ell`$ the calibrated cranio-caudal and lateral directions. Height is
ignored: on a phantom it is the surface, not an error.

## The two runs (2026-09-21)

Same phantom, same target, same calibration, same budgets and step size; only the model
differs.

| | Representative atlas | World model |
|---|---|---|
| Model | V-JEPA 2 + metric head + 90,800-frame atlas | V-JEPA 2 + DINO-WM predictor |
| Planner | CEM over a three-frame belief | one-step greedy over 8 candidates |
| Goal | population L4 target $`\mu`$ | 1,998 L4 appearance exemplars, nearest $`k = 5`$ |
| Start, along the spine | 70.3 mm | 95.3 mm |
| **Closest along the spine** ↓ | **1.2 mm** | 95.3 mm (the start) |
| End, along the spine ↓ | 22.9 mm | 178.0 mm |
| Steps | 60 (budget) | 47 (the arm stopped following) |

Read these as a demonstration, not a statistic:

- **One run per controller.**
- **The world model used the one-step greedy planner.** A single CEM plan with horizon 5
  took more than 15 minutes on the Jetson, and a 60-step run needs twelve of them.
- **The atlas used a three-frame belief**; the headline simulated controller is single-frame.
- **Success is measured along the spine.** Neither controller corrected the lateral offset
  set by hand before arming; this matches simulation, where the population target
  localises well along the spine and poorly across it.
- The world-model run walked away from L4 while its own goal cost went down: along the
  spine its cost is U-shaped, so it ranks actions by how far they move rather than where
  they go (`tools/wm_probe.py` reproduces the measurement; the run's README has the
  numbers).

## Safety

The console's STOP MOTION is an operational stop, not a replacement for the certified
emergency stop. Before phantom motion: test the sign of every axis without contact,
calibrate the probe's TCP and image orientation, confirm the tool's mass, start in shadow
mode (inference without motion), then one operator-confirmed step at a time, then short
loops. Human-subject use needs its own risk analysis, ethical approval, trained supervision,
validated force limits and an independent safety chain.

# Real-robot deployment

Both controllers were trained only on simulated ultrasound and moved **unchanged** to a Franka
Research 3 holding a convex probe over a lumbar-spine phantom, imaged live by a Siemens ACUSON
Juniper. This page is the complete record of how that rig was built and run: the wiring, the
network, the two computers and their ROS 2 graphs, the ultrasound path into the models, the
calibration, a session step by step, how runs are scored, and the failures met on the way with
their fixes. The code is the ROS 2 Jazzy package [`real_robot/rus_wm`](../real_robot/rus_wm);
the two recorded runs are in [`real_robot/runs`](../real_robot/runs).

<p align="center"><img src="assets/real_robot.png" width="100%" alt="The rig, and the place of the probe along the spine in the two runs"/></p>

**Contents** — [1 The rig](#1--the-rig) · [2 Wiring](#2--wiring) · [3 Network](#3--network-and-ros-2-domains) ·
[4 Robot PC](#4--robot-pc-ws1-franka-and-ros2_control) · [5 Inference PC](#5--inference-pc-ws2-bridge-ultrasound-models) ·
[6 Software](#6--the-software-on-ws2) · [7 Calibration](#7--calibration-before-a-run) · [8 A session](#8--running-a-closed-loop-session) ·
[9 Scoring](#9--how-a-run-is-scored) · [10 The two runs](#10--the-two-runs-2026-09-21) ·
[11 Troubleshooting](#11--troubleshooting) · [12 Safety](#12--safety)

## 1 · The rig

<p align="center"><img src="assets/deployment.png" width="100%" alt="From the scanner's live image to one robot step"/></p>

| | |
|---|---|
| Robot | Franka Research 3 and its Franka Control box; the probe sits in a 3-D-printed holder on the flange |
| Scanner | Siemens ACUSON Juniper with a convex probe; its display output feeds a video grabber on WS2 |
| Phantom | a lumbar-spine phantom in a water tank |
| WS1, robot PC | Ubuntu 22.04; runs Franka's ROS 2 stack in a Docker container (`franka_ros2`): libfranka, FCI, `ros2_control` at 1 kHz, the state broadcasters |
| WS2, inference PC | an NVIDIA Jetson (Ubuntu 24.04, ROS 2 Jazzy); runs ultrasound capture, the models, the closed loop and the operator console |
| Link | one NETGEAR switch; ROS 2 graphs bridged with `zenoh-bridge-ros2dds` |

The split is deliberate. **WS1 owns everything real-time**: the 1 kHz loop, interpolation,
joint limits, the watchdogs. **WS2 never closes a fast loop**: it asks WS1 for one small,
validated Cartesian step at a time.

## 2 · Wiring

```
Franka Research 3 arm ──(thick Franka cable)── C1  Franka Control  C2 ──(Ethernet)──┐
                                                                                     │
                                         WS1 ──(Ethernet)── NETGEAR switch ──────────┤
                                         WS2 ──(Ethernet)──────────┘                 │
Siemens ACUSON Juniper ──(display output)── video grabber ──(USB)── WS2
```

- **C1** is the arm cable: the thick, proprietary cable between Franka Control and the arm. It
  is not a network port.
- **C2** is Franka Control's network port, a normal RJ45 to the switch. This is the port FCI
  and the Franka Desk web interface use.
- **WS1 and WS2 do not need a direct cable**: all three (Franka C2, WS1, WS2) sit on the same
  switch.
- The scanner's display output reaches WS2 through a video grabber, which appears as a video
  device (`/dev/video0`); see [section 5](#5--inference-pc-ws2-bridge-ultrasound-models).

## 3 · Network and ROS 2 domains

All three devices share one private /24. Our rig's plan, to adapt to yours:

| Device | Address | Interface |
|---|---|---|
| Franka Control (C2) | `172.31.1.149` | — |
| WS1, robot PC | `172.31.1.160/24` | `eno1` |
| WS2, inference PC | `172.31.1.150/24` | `end0` |

The two computers run **separate ROS 2 graphs** joined by Zenoh:

| | `ROS_DOMAIN_ID` | Zenoh |
|---|---|---|
| WS1 | `10` | `zenoh-bridge-ros2dds` listening on TCP **7447** |
| WS2 | `15` | `zenoh-bridge-ros2dds -e tcp/172.31.1.160:7447`, an explicit client of WS1 |

Two bridges that are merely started on both sides do not find each other across the switch;
WS2's bridge must name WS1's endpoint (`-e`). Different domain ids on the two sides keep DDS
discovery local to each machine, so only what Zenoh routes crosses the link.

## 4 · Robot PC (WS1): Franka and `ros2_control`

**Before anything else, in Franka Desk** (the robot's web interface): unlock the joints,
**activate FCI**, and make sure the robot is not in *User stopped*, emergency stop or protective
stop.

Four terminals, each started with `export ROS_DOMAIN_ID=10`:

**Terminal 1, inside the Franka container: bring up the robot.**

```bash
docker start franka_ros2
docker exec -it franka_ros2 /bin/bash
export ROS_DOMAIN_ID=10
ros2 launch franka_bringup franka.launch.py \
  robot_ip:=172.31.1.149 \
  controllers_yaml:=/fr3_ws/src/controllers/config/controllers.yaml
```

A good start prints, in order: `Successfully connected to robot`, `Successful initialization of
hardware 'FrankaHardwareInterface'`, `Successful 'activate' of hardware 'FrankaHardwareInterface'`,
`controller_manager: update rate is 1000 Hz` and `Successful set up FIFO RT scheduling policy with
priority 98`. Leave it running.

**Terminal 2, on the host: load the motion controller.**

```bash
ros2 control load_controller --set-state active topic_joint_velocity_controller
ros2 control list_controllers
```

All three must be `active`:

| Controller | Publishes / accepts |
|---|---|
| `franka_robot_state_broadcaster` | `/franka_robot_state_broadcaster/{current_pose, robot_state, measured_joint_states, external_wrench_in_base_frame, ...}` |
| `joint_state_broadcaster` | `/joint_states` |
| `topic_joint_velocity_controller` | accepts `/topic_joint_velocity_controller/target_pose`: the only command WS2 ever sends |

**Terminal 3, on the host: the FR3 state interface.**

```bash
ros2 launch fr3_control fr3_state.launch.py
```

It publishes `/fr3/current_pose` and `/fr3/joint_states`, the pose the console and the inference
node read. Check the state stream before going on: `ros2 topic hz /joint_states` (about 30 Hz on
our rig) and `ros2 topic hz /tf` (about 15 Hz).

**Terminal 4, on the host: the Zenoh listener.**

```bash
ROS_DOMAIN_ID=10 zenoh-bridge-ros2dds
ss -lntp | grep 7447        # in another shell: the bridge listens on *:7447
```

## 5 · Inference PC (WS2): bridge, ultrasound, models

**The link.** Check the network first, then bridge:

```bash
ping 172.31.1.160                 # WS1 reachable over the switch
nc -vz 172.31.1.160 7447          # WS1's Zenoh port open
ROS_DOMAIN_ID=15 zenoh-bridge-ros2dds -e tcp/172.31.1.160:7447
```

In another terminal, `ROS_DOMAIN_ID=15 ros2 topic list` must now show WS1's graph:
`/fr3/current_pose`, `/fr3/joint_states`, `/joint_states`, `/tf`, `/tf_static`,
`/franka_robot_state_broadcaster/...` and `/topic_joint_velocity_controller/target_pose`. If it
shows only `/parameter_events` and `/rosout`, the bridges are not paired (see
[troubleshooting](#11--troubleshooting)).

**The ultrasound.** The Juniper's display output (1920 × 1200) arrives through the video grabber
as `/dev/video0`. `us_screen_pub` opens it, crops the image region and publishes it at 15 Hz on
`/frame_grabber/us_img`; the crop for the convex probe is in
[`config/screen_cap_config_convex.yaml`](../real_robot/rus_wm/config/screen_cap_config_convex.yaml)
(`x 520–1400, y 180–840`, `video_index: 0`). It warns when the picture stops changing, which is
what the scanner's FREEZE looks like from the outside.

**The environment.** WS2 runs the console under ROS 2 Jazzy with a Python environment that
also holds PyTorch and this repository:

```bash
source /opt/ros/jazzy/setup.bash
ln -s /path/to/DeepUS-Nav/real_robot/rus_wm ~/ros2_ws/src/rus_wm
cd ~/ros2_ws && colcon build --symlink-install --packages-select rus_wm && source install/setup.bash
export DEEPUSNAV_ROOT=/path/to/DeepUS-Nav          # checkpoints/robot/ and src/deepusnav live here
export ROS_DOMAIN_ID=15
ros2 launch rus_wm deepusnav_console.launch.py model:=atlas      # or model:=vjepa wm_planner:=greedy
```

The launch starts six nodes: `us_screen_pub`, `pose_throttle` (the pose at 10 Hz for
inference), `deepusnav_inference`, `deepusnav_auto_jog`, `deepusnav_jog_adapter` and the
console. The weights are the [`weights-v1.0`](https://github.com/JerryPlain/DeepUS-Nav/releases/tag/weights-v1.0)
release linked into [`checkpoints/robot/`](../checkpoints/robot); the frozen encoders must already
be on disk (`scripts/data/fetch_encoders.py`), because the node never downloads during an
experiment. The console's FR3 panel must read a **fresh pose** (e.g. `pose age 0.02 s`) before
anything moves.

## 6 · The software on WS2

| Node (`rus_wm/rus_wm/`) | Role |
|---|---|
| `us_screen_pub.py` | captures the scanner's display, crops the image, publishes `/frame_grabber/us_img` |
| `fan_rectify.py` | resamples the convex sector into the simulator's linear-array window |
| `deepusnav_inference.py` | the guarded inference worker: model profiles, the representative atlas, the world-model planner; publishes the proposed action and a JSON status on `/deepusnav/atlas/localisation` |
| `atlas_runtime.py` | the representative atlas outside ROS: metric head, 90,800-frame bank, three-frame belief, CEM |
| `wm_planner.py` | the world-model route: appearance goal, CEM or the one-step greedy variant |
| `surface_motion.py` | maps a policy action to a displacement in the robot base frame |
| `auto_jog.py` | the closed loop: arms, paces, applies budgets and stop rules, publishes one jog per step |
| `jog_adapter.py` | validates each jog and turns it into an absolute target pose for WS1's controller |
| `deepusnav_console.py` | the Qt operator console: live and rectified image, robot state, belief, STOP MOTION |
| `run_metrics.py` | scores a recorded run against the hand-marked target |

Operator tools (`rus_wm/tools/`) cover calibration, the autonomous-run driver, recording and
plotting; [`tools/README.md`](../real_robot/rus_wm/tools/README.md) lists each one.

### ROS 2 interface

<p align="center"><img src="assets/system.png" width="100%" alt="The two workstations, the Zenoh link, and how a move and the arm's pose travel"/></p>

| Topic / service | Type | From → to | Rate |
|---|---|---|---|
| **WS1 → WS2** (over Zenoh) | | | |
| `/fr3/current_pose` | `geometry_msgs/PoseStamped` | `fr3_state` → jog adapter, pose throttle, console | 100 Hz |
| `/fr3/joint_states` | `sensor_msgs/JointState` | `fr3_state` → console | |
| `/fr3/state/external_wrench`, `/fr3/state/mode` | `geometry_msgs/WrenchStamped`, `std_msgs/String` | `fr3_state` → console | |
| `/fr3/operator/stop`, `/fr3/operator/reset` | `std_srvs/Trigger` (services) | console → WS1 | on demand |
| **WS2 → WS1** (over Zenoh) | | | |
| `/topic_joint_velocity_controller/target_pose` | `geometry_msgs/PoseStamped` | jog adapter → `topic_joint_velocity_controller` | one per accepted step |
| **On WS2** | | | |
| `/frame_grabber/us_img` | `sensor_msgs/Image` | `us_screen_pub` → inference, console | 15 Hz, sensor QoS |
| `/frame_grabber/screen` | `sensor_msgs/Image` | `us_screen_pub` → `fan_fit.py` (the whole display) | reliable, depth 1 |
| `/fr3/current_pose_throttled` | `geometry_msgs/PoseStamped` | `pose_throttle` → inference | 10 Hz, sample and hold |
| `/deepusnav/inference/encoder_input` | `sensor_msgs/Image` | inference → the session's bag (the rectified frame the encoder saw, 150 × 200 pixels) | 1 Hz |
| `/deepusnav/atlas/localisation` | `std_msgs/String` (JSON) | inference → auto-jog, console, tools | 1 Hz, latched |
| `/deepusnav/inference/action_proposal` | `std_msgs/Float32MultiArray` | inference → the bag only; not wired to the jog adapter | 1 Hz |
| `/deepusnav/inference/status` | `std_msgs/String` | inference → console, auto-jog | |
| `/deepusnav/operator/jog_command` | `geometry_msgs/Vector3Stamped` | auto-jog (or the console's buttons) → jog adapter | ≤ 1 per step |
| `/deepusnav/operator/jog_status` | `std_msgs/String` | jog adapter → auto-jog, console | |
| `/deepusnav/auto/status` | `std_msgs/String` | auto-jog → console, `auto_cli.py` | latched |
| `/deepusnav/auto/set_armed`, `/deepusnav/inference/set_enabled` | `std_srvs/SetBool` (services) | console, tools → auto-jog, inference | on demand |

All names and limits live in one file,
[`config/deepusnav_console.yaml`](../real_robot/rus_wm/config/deepusnav_console.yaml), which also lists
the topics each session records to a bag.

### From a convex sector to the atlas's window

The atlas was built on SonoGym's linear array: 150 × 200 pixels at 0.5 mm, 75 mm by 100 mm, the
transducer face along the top row. The scanner shows a convex sector instead. Its display is
already scan-converted, so every pixel inside the sector is a Cartesian position in the tissue,
and a 75 × 100 mm rectangle hanging from the centre of the face arc is what a linear array on
that skin point would have imaged. `fan_fit.py` fits the sector on the live picture: the centre and
the face radius from the arc of the transducer's face, the far arc on the axis below it, the angle
from the sides. The scanner's depth setting then gives the scale, and the probe's radius checks it.
`FanRectifier` remaps every frame with one `cv2.remap`:

```math
x = \Big(i - \tfrac{W}{2} + \tfrac12\Big)\,p,\qquad z = \Big(j + \tfrac12\Big)\,p,\qquad p = 0.5\ \mathrm{mm}
```

for output column $`i`$ and row $`j`$, with pixels outside the sector set to zero. Speckle
statistics, the resolution a curved array loses with depth and oblique reflections at the fan's
edges are not corrected.

**The fit of 2026-09-21 was wrong, and both recorded runs used it.** It found a face radius of
302 display pixels and, with the probe's 60 mm, a scale of 0.199 mm per pixel. On the scanner's own
depth ticks, 10 cm are 609 pixels: 0.164 mm per pixel, with a face radius of 378 pixels. The window
that the models got was therefore 62 × 83 mm instead of 75 × 100 mm and began 14 mm below the face.

The cause was one assumption: that the two sides of the sector cross at the centre of its arcs. This
scanner steers its outer beams outwards, and the sides cross 73 pixels (12 mm) below that centre.
Even on a sector that is lit completely, the old fit returns 310 pixels for the face; where one side
of the probe stands off the phantom and stays dark, the crossing point moves further.

**The fit now starts from the face arc**, the one edge that is bright in every picture, and does not
use the crossing point at all. On single pictures from the same scanner, the first of each of 15
sweeps and one per second of both runs, 199 in all, it returns 378 to 381 pixels every time; the old
fit returned anything from 239 to 4,908. The far arc is often dark in a single picture, so `fan_fit.py`
collects the brightest value of every pixel while the probe moves, and refuses a scale when the
scanner's depth and the probe's radius contradict each other. In the 15 sweeps that happened twice,
both times because the deepest part had never lit up. The defaults in the yaml are now the right
ones for this crop at 10 cm. Neither run has been repeated with them.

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

The policy's action $`a \in [-1, 1]^3`$ becomes a surface step exactly as in simulation, clipped
to 3 mm per axis. `surface_motion.py` maps the two surface axes through the calibrated basis
(lateral and cranio-caudal directions in the base frame, measured on the rig), and `auto_jog.py`
publishes the in-plane translation as one jog in `fr3_link0`. The rotation $`\Delta\alpha`$ is
planned but not commanded, and no depth component is sent: the probe slides in the calibrated
plane at constant height.

Every jog passes the adapter's guards before anything moves: a fresh pose (≤ 0.5 s) and a fresh
command (≤ 0.5 s), at least 0.15 s since the last accepted jog, a finite step of at most 50 mm, a
known frame, a workspace box, and a controller that is actually subscribed. A rejection publishes
nothing. The accepted step is added to the measured pose and sent as an absolute target on
`/topic_joint_velocity_controller/target_pose`, which Zenoh carries to WS1. The loop itself stops
on its step budget (60) or travel budget (300 mm), three rejected or unfollowed jogs, a plan with
a depth component, or a sustained rise in the atlas's own expected cost; past 25 mm from the
arming line it stops moving further outward laterally.

## 7 · Calibration before a run

In order, from `real_robot/rus_wm/tools/`, with `ROS_DOMAIN_ID=15`:

1. **Manual jog check.** In the console, enable manual jog and press ±X, ±Y, ±Z with a 1 mm
   step and the probe out of contact: each press must report `Jog accepted and target pose
   published` and move the arm in the expected direction.
2. **Surface axes.** `python axis_probe3.py +Y 25` jogs one base axis while watching the image
   and reports whether it moves the picture laterally or along the spine; repeat for `+X`. Enter
   the result as `surface_lateral_mm` and `surface_cranio_caudal_mm` in
   `config/deepusnav_console.yaml`. On our rig: base +X lateral, +Y cranial, −Z into the body.
3. **The fan.** Set the scanner depth to at least 10 cm, run
   `python fan_fit.py --depth-cm 10 --probe-radius-mm 60 --apply` and move the probe slowly for the
   20 seconds it takes. The console then shows the rectified picture beside the raw one. In
   `recordings/fan_fit/<time>/overlay.png` both arcs have to lie on the edges of the sector and the
   window has to start on the face.
4. **Tracking.** `python track_check.py` while jogging by hand: the belief must follow the probe
   before a closed-loop run is worth starting.
5. **The target.** Hold the probe over L4 by hand and run `python mark_target.py --note "..."`;
   it averages one second of poses into `recordings/target_pose.json`. Every run is scored against
   this pose; redo it whenever the phantom moves.
6. **The start.** Move away from the target along the spine (`to_target.py` guides the hand
   jog); the lateral offset at arming is the operator's.

## 8 · Running a closed-loop session

The daily order, from power-on to an autonomous run:

| # | Where | What | Check |
|---|---|---|---|
| 1 | hardware | Franka Control, switch, WS1, WS2, scanner on; Desk: joints unlocked, FCI active, not stopped | Desk shows the robot ready |
| 2 | WS1 T1 | `franka_bringup` in the `franka_ros2` container | `Successfully connected to robot`, 1000 Hz |
| 3 | WS1 T2 | load `topic_joint_velocity_controller` | three controllers `active` |
| 4 | WS1 T3 | `fr3_state.launch.py` | `/joint_states` ≈ 30 Hz, `/tf` ≈ 15 Hz |
| 5 | WS1 T4 | `zenoh-bridge-ros2dds` | listening on `*:7447` |
| 6 | WS2 T1 | `zenoh-bridge-ros2dds -e tcp/172.31.1.160:7447` | `ros2 topic list` shows `/fr3/current_pose` |
| 7 | WS2 T2 | `ros2 launch rus_wm deepusnav_console.launch.py model:=…` | console: fresh pose, live image, inference `running` |
| 8 | WS2 | calibration ([section 7](#7--calibration-before-a-run)) | tracking follows the probe |
| 9 | WS2 | `python tools/auto_cli.py run`, press `a` | the run arms and the console recording starts |

**STOP MOTION** in the console, any key in `auto_cli.py`'s live view, or `python tools/stop.py`
ends a run. A run writes `<date>__<profile>__<planner>__step<mm>_int<s>__<tag>.{mp4,json,csv}`:
the console's screen recording, every setting in effect, and one CSV row per control tick (cost,
proposal, pose, error). `tools/evaluate.py` scores every run and `tools/plot_run.py` draws it.

## 9 · How a run is scored

The error is measured in the phantom's surface plane, against the hand-marked target:

```math
e = p_{xy} - t_{xy},\qquad \text{along the spine} = |e \cdot \hat c|,\qquad \text{lateral} = e \cdot \hat\ell
```

with $`\hat c`$ and $`\hat\ell`$ the calibrated cranio-caudal and lateral directions. Height is
ignored: on a phantom it is the surface, not an error.

## 10 · The two runs (2026-09-21)

Same phantom, same target, same calibration, same budgets and step size; only the model differs.

| | Representative atlas | World model |
|---|---|---|
| Model | V-JEPA 2 + metric head + 90,800-frame atlas | V-JEPA 2 + DINO-WM predictor |
| Planner | CEM over a three-frame belief | one-step greedy over 8 candidates |
| Goal | population L4 target $`\mu`$ | 1,998 L4 appearance exemplars, nearest $`k = 5`$ |
| Start, along the spine | 70.3 mm before L4 | 95.3 mm before L4 |
| **End, along the spine** | **22.9 mm beyond L4** | 178.0 mm before L4 |
| Closest along the spine | 1.2 mm, while passing L4 | 95.3 mm (the start) |
| Steps | 60 (budget) | 47 (the arm stopped following) |

Read these as a demonstration, not a statistic:

- **One run per controller.**
- **The world model used the one-step greedy planner.** A single CEM plan with horizon 5 took
  more than 15 minutes on the Jetson, and a 60-step run needs twelve of them.
- **The atlas used a three-frame belief**; the headline simulated controller is single-frame.
- **The atlas run passed L4 but did not stop there.** It crossed the level of L4 after 57 s without
  stopping and ended swinging 20 to 29 mm beyond. Its own expected distance to L4 does not follow
  the true one, and after the crossing only 13 of 43 plans point back
  ([the run's README](../real_robot/runs/atlas/README.md)).
- **The window was too small in both runs** ([section 6](#from-a-convex-sector-to-the-atlass-window)).
  With the right one, replayed on the recorded pictures, the atlas's estimate still does not
  follow the probe.
- **Distances are given along the spine.** Neither controller corrected the lateral offset set by
  hand before arming; in simulation, too, the population target localises well along the spine
  and poorly across it.
- The world-model run walked away from L4 while its own goal cost went down: along the spine its
  cost is U-shaped, so it ranks actions by how far they move rather than where they go
  (`tools/wm_probe.py` reproduces the measurement; the run's README has the numbers).

## 11 · Troubleshooting

What actually went wrong while the rig was brought up, and what fixed it:

| Symptom | Cause | Fix |
|---|---|---|
| `Connection to FCI refused. Please install FCI feature or enable FCI mode in Desk.` | FCI not active | Desk → activate FCI, then relaunch `franka_bringup` |
| `Move command rejected: command not possible in the current mode ("User stopped")` | FCI connected, but the robot is stopped | release the user stop / unlock in Desk; FCI refused and User stopped are different failures |
| `docker exec ... container is not running` | the container was stopped | `docker start franka_ros2` first |
| WS2's `ros2 topic list` shows only `/parameter_events` and `/rosout` | the two Zenoh bridges are not paired | start WS2's bridge with `-e tcp/<WS1>:7447`; check `nc -vz <WS1> 7447`; WS1 domain 10, WS2 domain 15 |
| console: `Robot: disconnected`, `Jog rejected: robot pose is stale` | no `/fr3/current_pose` on WS2 | WS1 Terminal 3 (`fr3_state`) running, and the bridge paired |
| console: `US: waiting`, black live image | no frames on `/frame_grabber/us_img` | the grabber's `video_index`, the crop in `screen_cap_config_convex.yaml`, the scanner not frozen |
| `ModuleNotFoundError: No module named 'models'` in the inference node | an early version imported the model code from the wrong place | the node now imports `deepusnav` from `$DEEPUSNAV_ROOT/src` and refuses to start, saying so, if that checkout is missing; set `DEEPUSNAV_ROOT` |
| status shows `RAW FAN` instead of `rectified NN%` | no fan fit for the current crop or depth | rerun `fan_fit.py --apply` after any change of crop or scanner depth |
| the rectified picture starts below the probe's face | the fan's numbers belong to another crop or scanner depth, or come from the fit before the correction ([section 6](#from-a-convex-sector-to-the-atlass-window)) | rerun `fan_fit.py --depth-cm <D> --probe-radius-mm 60 --apply` |
| `fan_fit.py`: `part of the sector is still dark, or one of the two lengths is wrong` | the far arc has not lit up yet, or the depth setting on the scanner is another one | read the depth off `screen.png`, then fit again and move the probe more (`--seconds 40`) |

## 12 · Safety

The console's STOP MOTION is an operational stop, not a replacement for the certified emergency
stop. Before phantom motion: test the sign of every axis without contact, calibrate the probe's
TCP and image orientation, confirm the tool's mass, start in shadow mode (inference without
motion), then one operator-confirmed step at a time, then short loops. Human-subject use needs
its own risk analysis, ethical approval, trained supervision, validated force limits and an
independent safety chain.

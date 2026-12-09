<div align="center">

# DeepUS-Nav

**Towards Fully Autonomous Robotic Ultrasound Navigation**

<sub>A representative atlas against latent world models, on unseen patients in CT-based simulation and on a Franka FR3</sub>

[![Python](https://img.shields.io/badge/python-3.10%E2%80%933.12-3776AB?logo=python&logoColor=white)](#installation)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org)
[![ROS 2](https://img.shields.io/badge/ROS%202-Jazzy-22314E?logo=ros&logoColor=white)](real_robot/rus_wm)
[![Robot](https://img.shields.io/badge/robot-Franka%20FR3-555555)](docs/deployment.md)
[![Dataset](https://img.shields.io/badge/%F0%9F%A4%97%20datasets-DeepUS--Nav-FFD21E)](https://huggingface.co/collections/jerryplain13/deepus-nav-6b187a350eb69c71b14a4ee2)
[![Tests](https://github.com/JerryPlain/DeepUS-Nav/actions/workflows/ci.yml/badge.svg)](https://github.com/JerryPlain/DeepUS-Nav/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

<a href="docs/assets/hero.mp4"><img src="docs/assets/hero.gif" width="100%" alt="An FR3 scanning a CT patient's lumbar spine in simulation, L4 in gold, beside the B-mode it sees and its distance to the target"/></a>

<sub>A test patient the models never saw, built from its CT (lumbar spine inside the skin, L4 in gold,
the target plane outlined). The camera moves in on the probe as the representative atlas steps from its
start towards L4; beside it, the B-mode image it was given at each logged step and its distance to the
L4 plane, with the world model's from the same start. L4 lights up once the logged distance is within
30 mm. The simulator moves the probe directly; the FR3 is drawn around it, placed by inverse kinematics
at every logged probe pose. <a href="docs/assets/hero.mp4">Full video</a> &middot;
<a href="docs/assets/trailer.mp4">both controllers side by side</a> &middot;
<code>scripts/report/render_card.py</code> &middot; the real robot is <a href="#real-robot">below</a>.</sub>

**[Interactive demo](https://jerryplain.github.io/DeepUS-Nav/)** · **[🤗 Datasets](https://huggingface.co/collections/jerryplain13/deepus-nav-6b187a350eb69c71b14a4ee2)** ·
**[Trained weights](https://github.com/JerryPlain/DeepUS-Nav/releases/tag/weights-v1.0)**

If DeepUS-Nav is useful to you, please consider giving it a ⭐ — it helps others find it.

[Task](#the-task) · [Data](#data-built-from-ct-and-why) · [Method](#how-it-works) · [Results](#results) · [Real robot](#real-robot) · [Reproduce](#reproduce-end-to-end) · [Citation](#citation)

</div>

A robotic ultrasound probe starts somewhere on the back of a patient it has never seen and has
to reach the transverse imaging plane through the **L4** vertebra. It is given only what a robot
has at the bedside: the current B-mode frame and its own motion. No CT of the patient, no
registration, no image of the target. DeepUS-Nav compares two ways to represent what the probe
sees, on the **same frozen encoder and the same planner**:

- a **world model** imagines the next view for each candidate action and moves toward views
  that look like L4 in other patients;
- the **representative atlas** places the current view in a canonical spine coordinate frame,
  by retrieving training frames whose probe positions are known, and moves that position
  toward the population L4 target.

<p align="center"><img src="docs/assets/overview.png" width="100%" alt="Two representations, one encoder, one planner"/></p>

## Highlights

- **83 unseen patients, 249 paired episodes.** The representative atlas ends over the target
  vertebra 62.7 % of the time against 30.9 % for the world model, ends 12.8 mm closer, and
  plans in a fifth of the time.
- **Anatomy as the representation.** A 32-d metric embedding in which distance is anatomical
  millimetres, and an atlas of 90,800 frames from 227 training patients, each labelled with
  where the probe was in a canonical spine frame. Localisation on test: 27.4 mm median
  (chance 65.3 mm).
- **World models done properly.** DINO-WM and V-JEPA 2-AC predictors reimplemented and
  trained on two frozen encoders, selected on validation, planned with MPC around CEM.
- **Open data, built from CT.** 417 TotalSegmentator patients and 8.76 M rendered ultrasound
  transitions, released on Hugging Face; patient-level splits, every number recomputed from
  per-episode ledgers.
- **Moved unchanged to a real robot.** Two computers, ROS 2 and Zenoh around a Franka FR3, a
  Siemens scanner's live B-mode rectified into the simulator's window, guarded jogs. Along the
  spine the atlas closed 70.3 mm to 1.2 mm; the world model drifted from 95.3 to 178 mm.

## The task

The controller acts in closed loop. Each step it reads the current frame and moves the probe by
$`a = (\Delta x, \Delta z, \Delta\alpha)`$: at most 3 mm along each surface axis and 0.1 rad in
plane. The goal is the probe pose whose transverse imaging plane cuts L4. An episode is 80 steps
from a random start on the lumbar region, three episodes per patient, with the same three starts
for every controller. The primary metric, **dwell@30**, asks for at least five consecutive steps
within 30 mm of the goal; the others are in [Results](#results). Every number below is on 83
patients no model has seen.

## Data: built from CT, and why

**Why build it.** Learning and judging probe navigation needs three things real scanning cannot
supply at scale: the exact anatomical position of every frame, for hundreds of patients;
action-conditioned transitions $`(I_t, a_t, I_{t+1})`$, including what *several* actions would
have shown from the same state; and enough unseen patients to evaluate on. A CT supplies the
anatomy, so every frame rendered from it comes with its pose, its vertebra labels and its exact
distance to the target, and any number of probe motions can be tried from any state. Both
datasets are public.

<p align="center"><img src="docs/assets/dataset.png" width="100%" alt="A patient from CT, a rollout and a counterfactual fan"/></p>

**How it is built.**

1. **Patients.** [TotalSegmentator v2.0.1](https://zenodo.org/records/10047292) has 1,228 CTs with
   117 labelled structures. Each is resampled to 1.5 mm, the body is segmented and the **back
   surface becomes a height map** with outward normals, so a probe pose is a skin point plus an
   in-plane angle. A case is kept only if all of L1–L5 are present and reachable from the back:
   1,228 → 672 (body intact, QC) → **417 patients**.
2. **Splits by patient, never by frame:** 292 train, 42 validation, 83 test. Two frames of one
   patient share an anatomy, so a frame-level split would leak the test patients. Every
   population quantity (the atlas, the L4 target, the motion map) uses training patients only.
3. **Canonical spine coordinates.** Each probe position is mapped to $`u = \Phi(x)`$ in a frame
   whose cranio-caudal axis is the patient's own L5 → L1 axis (L5 at 0.1, L1 at 0.9), with the
   spine's curvature straightened by a quadratic through the L1–L5 centroids. The same anatomical
   place then has nearly the same $`u`$ in every patient, which is what lets one patient's frames
   tell another where it is. The scale $`s = (348, 251, 165)`$ mm per unit turns canonical
   distances back into millimetres.
4. **Ultrasound.** At a pose the CT and labels are resliced on a linear array of 150 × 200
   samples at 0.5 mm (75 × 100 mm) and rendered by SonoGym's model-based renderer. Frequency,
   time-gain compensation, point-spread function, speckle and gain are **randomised per frame**,
   so no model can key on one scanner setting.
5. **Transitions, two kinds per patient.** *Rollouts* (100 random walks of 50 steps, 5,000 edges)
   give the temporal windows a world model trains on. *Counterfactual fans* (2,000 anchor states,
   8 actions each, every successor rendered, 16,000 edges) give the true outcome of several actions
   from one state: what action conditioning and one-step ranking must be judged against, and,
   at 400 frames per patient, the frames the atlas is built from. In total **8,757,000 edges**
   (6.13 M train, 0.88 M val, 1.74 M test), each shard QC-checked.

| Dataset | What it holds | Size |
|---|---|---|
| [🤗 **jerryplain13/DeepUS-Nav-Patients**](https://huggingface.co/datasets/jerryplain13/DeepUS-Nav-Patients) | 417 patients: CT at 1.5 mm, labels, the back surface, L1–L5 targets, the split | 38 GB |
| [🤗 **jerryplain13/DeepUS-Nav-Transitions**](https://huggingface.co/datasets/jerryplain13/DeepUS-Nav-Transitions) | 8,757,000 rendered transitions with probe states and true distances, one shard per patient | 69 GB |

```bash
pip install -U "huggingface_hub[cli]"
huggingface-cli download jerryplain13/DeepUS-Nav-Patients    --repo-type dataset --local-dir data
huggingface-cli download jerryplain13/DeepUS-Nav-Transitions --repo-type dataset --local-dir data/out/main
```

[`docs/dataset.md`](docs/dataset.md) has every detail: the rejection reasons, the file layout,
the renderer, the QC and how each training set is derived from the transitions.

## How it works

Both controllers share a frozen **V-JEPA 2 ViT-L** encoder and a **CEM planner**, and differ only
in the representation they plan in. Freezing the encoder and fixing the planner is deliberate:
whatever separates the two results is the representation, not a better feature extractor or
search.

**The shared loop (model-predictive control).** Every step: encode the current frame; sample
300 candidate actions, score each with the representation's cost, refit a Gaussian to the best
30, repeat 10 times; execute the best action; observe the new frame; plan again. The horizon
is one step: the probe never commits to more than one 3 mm move before it looks again.

### World model: predict what the next view looks like

A predictor $`f_\theta`$ imagines the encoder's tokens after an action,
$`\hat z_{t+1} = f_\theta(z_{t-h+1:t}, a)`$. Two published recipes are reimplemented, DINO-WM
(6 layers, 4-frame history, latent MSE) and V-JEPA 2-AC (24 layers, 8-frame history, L1 plus a
two-step rollout term), each on DINOv2 ViT-S/14 and V-JEPA 2 ViT-L, trained on the 292 training
patients' rollouts and fans. The four were run on validation and **V-JEPA 2 + DINO-WM was
selected** (dwell@30 0.579 against 0.365, 0.294 and 0.262).

The patient's own L4 view does not exist at the bedside, so the goal is an **appearance
prototype**: the 1,998 training frames taken within 15 mm of the population L4 target, from
170 patients. The cost of an action is the distance from the imagined latent to its five
nearest goal exemplars,
$`C_\mathrm{WM}(a) = \tfrac15 \sum_{g \in \mathrm{kNN}_5(\hat z_{t+1})} \lVert \mathrm{pool}(\hat z_{t+1}) - g \rVert`$.
Its weakness is built in: L3, L4 and L5 look alike in ultrasound, so "looks like L4" is often
satisfied one vertebra away.

### Representative atlas: place the view in anatomy

<p align="center"><img src="docs/assets/atlas.png" width="100%" alt="The representative atlas: built once from training patients, used at every step"/></p>

<sub>(a) Built once: real training frames, each with the canonical position of the probe that took
it, pass through the frozen encoder, a 4 × 4 pooling and the metric head into the 90,800-row atlas.
(b) The loop the controller runs at every step. (c) Real data from one atlas episode on test
patient s0940: the 32 retrieved hypotheses (dot size = weight) at the start and at step 30, the
probe's true path, and the population L4 target; grey, all 90,800 atlas positions.
<code>scripts/report/plot_atlas.py</code></sub>

The atlas answers a different question: not *what will I see* but **where am I**, and then
*where will this action take me*. Each design choice below is there for a reason that can be
checked:

1. **A coarse grid of frozen features.** The 16 × 16 V-JEPA 2 tokens are pooled to a 4 × 4 grid
   (16,384-d): coarse enough to average speckle away, fine enough to keep where in the image the
   bright bone surfaces are.
2. **A metric head, so that distance means millimetres.** An MLP $`g_\phi`$
   (16,384 → 512 → 512 → 32, GELU) is trained on frame pairs so that embedding distance *equals*
   anatomical distance:
   $`\mathcal{L} = \big(\lVert g_\phi(x_i) - g_\phi(x_j)\rVert - \lVert (u_i - u_j) \odot s \rVert\big)^2`$.
   Why not regress the position directly? A regressor that is unsure between L3 and L5 answers
   with their average, a confident and wrong L4; a metric space queried by retrieval can only
   answer with places training patients actually were. Why not a contrastive loss, as earlier
   ultrasound localisers use? Regressing the distance has no temperature and no positive
   threshold to tune, and leaves the embedding in millimetres. The scale $`s`$ is the
   population mean, so that the target is one metric across patients.
3. **The atlas itself.** 90,800 training frames from 227 patients (400 each, from their fans),
   stored as 32-d embeddings with the canonical position $`u_j`$ of the probe that took them.
   25 further training patients are held out to check the head: median localisation error
   26.0 mm on them, **27.4 mm on the 83 test patients** (chance 65.3 mm).
4. **Retrieval keeps the hypotheses apart.** A new frame retrieves its $`k = 32`$ nearest atlas
   frames with weights $`w_j \propto 1/d_j`$. The result is a set $`\{u_j, w_j\}`$, not one point:
   when the neighbours split between L3 and L5 they stay two hypotheses instead of averaging onto
   a false L4.
5. **Motion from the robot, not from the image.** A candidate action's displacement
   $`\Delta x(a)`$ on the skin comes from the robot's own surface model, and the population-mean
   world-to-canonical map $`A`$ moves every hypothesis by $`A\,\Delta x(a)`$. Nothing has to be
   imagined; the probe knows how it moves.
6. **One target for everyone.** $`\mu`$ is the mean canonical position of the training
   patients' *goal poses*: the probe pose whose imaging plane cuts L4. Using the pose rather than
   the vertebra's centroid matters: matching the centroid's surface position leaves L4 more than
   3 mm out of the image plane in 84 % of patients, while the solved pose makes L4 the most visible
   vertebra in 98.3 % of them (63.3 % otherwise).
7. **The cost is the expected distance of the whole belief**, not the distance of its mean,
   which can fall on L4 exactly when the neighbours split between L3 and L5:

```math
C_\mathrm{atlas}(a) = \sum_j w_j \,\big\lVert \big(u_j + A\,\Delta x(a) - \mu\big) \odot s \big\rVert
```

8. **Belief over time (optional).** The single-frame posterior can be multiplied along the
   odometry over the last $`K`$ frames, as in Markov localisation. The simulation headline uses
   $`K = 1`$; the real robot used $`K = 3`$.

Which parts carry the result, on validation (dwell@30, %, ↑):

| Representative atlas, three-frame belief | bank coordinates shuffled | motion map shuffled | no odometry | world model as odometry |
|:---:|:---:|:---:|:---:|:---:|
| **73.8** | 58.7 | 42.1 | 49.2 | 55.6 |

Both the anatomical labels of the atlas and the probe's own motion are needed.
[`docs/architecture.md`](docs/architecture.md) gives the formal definitions, the canonical
frame and the metrics.

## Results

83 test patients, three paired 80-step episodes each, the same start poses for both
controllers. Patient-level means; paired differences with a 95 % patient-bootstrap interval.
↑ higher is better, ↓ lower is better.

<p align="center"><img src="docs/assets/results.png" width="100%" alt="Distance to the goal, rates and per-axis error"/></p>

| | World model | Representative atlas | Δ [95 % CI] |
|---|:---:|:---:|:---:|
| 30-mm reach (%) ↑ | 75.3 | 81.7 | +6.4 [−1.2, +14.3] |
| dwell@30, primary (%) ↑ | 71.1 | **78.3** | +7.2 [+0.8, +14.1] |
| Final error (mm) ↓ | 49.5 | **37.5** | −12.8 [−17.4, −8.0] |
| At target level (%) ↑ | 30.9 | **62.7** | +31.7 [+23.7, +39.8] |
| L4 in final image (%) ↑ | 47.0 | **71.9** | +24.9 [+17.3, +32.5] |
| Cranio-caudal error (mm) ↓ | 26.9 | **14.2** | −12.8 [−16.2, −9.2] |
| Lateral error (mm) ↓ | 34.2 | **27.8** | −6.4 [−11.4, −1.4] |
| Time per step (s) ↓ | 6.72 | **1.45** | |

Random actions reach 30 mm in 9.4 % of episodes and end over the target vertebra in 28.1 %.

**What this says.**

- **Both find the region; the atlas stays on the right vertebra.** Reach rates are close,
  but the world model's appearance goal cannot tell L4 from its neighbours: it ends at the
  target level 30.9 % of the time, close to the 28.1 % of random actions.
- **The atlas's anatomy and the probe's motion both matter.** On validation, shuffling the
  atlas's coordinates drops dwell@30 from 73.8 to 58.7 %, removing odometry to 49.2 %, and
  scrambling the motion map to 42.1 %.
- **A population prior has a floor.** The L4 target itself varies across patients by 19.7 mm
  laterally and 15.2 mm along the spine (s.d.). The atlas's cranio-caudal error is at that
  floor; neither controller corrects the lateral offset.

All tables, with every reference policy and ablation, are in [`results/`](results); each
is regenerated from the ledgers by a script.

## Real robot

Both models, trained only on simulated ultrasound, ran **unchanged** on a Franka Research 3
holding a convex probe over a lumbar-spine phantom, imaged live by a Siemens ACUSON Juniper.

<p align="center"><img src="docs/assets/deployment.png" width="100%" alt="From the scanner's live image to one robot step"/></p>

<sub>(a) The rig. (b) The Siemens scanner's live B-mode during the representative atlas run. (c) The same frame resampled into the
simulator's 75 × 100 mm linear-array window, which is what the encoder sees. (d) WS2 plans one step; the guards check it;
WS1 executes it at 1 kHz.</sub>

### The system

| Machine | Role | Software | `ROS_DOMAIN_ID` | Address on our rig |
|---|---|---|:---:|---|
| Franka Control (C2) | the FR3's real-time controller, reached over FCI | Franka system image | — | `172.31.1.149` |
| **WS1**, robot PC | drives the arm at 1 kHz | ROS 2 `franka_ros2` in Docker: `franka_bringup`, `ros2_control`, state broadcasters, `topic_joint_velocity_controller`, `fr3_state` | `10` | `172.31.1.160/24` |
| **WS2**, Jetson | everything else: ultrasound capture, the models, the planner, the guarded loop, the console | ROS 2 Jazzy, PyTorch, this repository ([`real_robot/rus_wm`](real_robot/rus_wm)) | `15` | `172.31.1.150/24` |
| Siemens ACUSON Juniper | live B-mode, convex probe on the FR3 flange | its display output → a USB video grabber → WS2's `/dev/video0` | — | — |

All three are on one switch. WS2 only ever sends the arm **an absolute target pose**; the
real-time loop, interpolation and the hardware's own limits stay on WS1 and the controller.

### How the two workstations talk

ROS 2 nodes find each other by DDS discovery, which is scoped by `ROS_DOMAIN_ID`. Putting both
machines in one domain would let WS1's 1 kHz graph discover, and be discovered by, every process on
the Jetson, and would rely on DDS multicast working between a Docker container and another machine.
Instead each computer keeps **its own graph** (WS1 in domain 10, WS2 in 15) and
[`zenoh-bridge-ros2dds`](https://github.com/eclipse-zenoh/zenoh-plugin-ros2dds) joins them. On each
side the bridge subscribes to the local DDS topics, carries them over **one TCP connection** as
Zenoh, and republishes them as DDS on the other side; services are routed the same way. WS1's
bridge listens on TCP **7447**; WS2's bridge is started as an explicit client of that endpoint
(`-e tcp/<WS1>:7447`), because two bridges that are merely started on both sides do not find
each other across this switch. To every node the remote topics then look local: the console on
WS2 subscribes to `/fr3/current_pose` as if `fr3_state` ran next to it, and the target pose WS2
publishes arrives at WS1's controller as a local publication.

### ROS 2 interface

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
| `/deepusnav/inference/encoder_input` | `sensor_msgs/Image` | inference → the session's bag (the rectified 75 × 100 mm frame the encoder saw) | 1 Hz |
| `/deepusnav/atlas/localisation` | `std_msgs/String` (JSON) | inference → auto-jog, console, tools | 1 Hz, latched |
| `/deepusnav/inference/action_proposal` | `std_msgs/Float32MultiArray` | inference → the bag only; not wired to the jog adapter | 1 Hz |
| `/deepusnav/inference/status` | `std_msgs/String` | inference → console, auto-jog | |
| `/deepusnav/operator/jog_command` | `geometry_msgs/Vector3Stamped` | auto-jog (or the console's buttons) → jog adapter | ≤ 1 per step |
| `/deepusnav/operator/jog_status` | `std_msgs/String` | jog adapter → auto-jog, console | |
| `/deepusnav/auto/status` | `std_msgs/String` | auto-jog → console, `auto_cli.py` | latched |
| `/deepusnav/auto/set_armed`, `/deepusnav/inference/set_enabled` | `std_srvs/SetBool` (services) | console, tools → auto-jog, inference | on demand |

All names and limits live in one file,
[`config/deepusnav_console.yaml`](real_robot/rus_wm/config/deepusnav_console.yaml), which also lists
the topics each session records to a bag.

### One control step

1. **Image.** `us_screen_pub` grabs the scanner's display from `/dev/video0`, crops the image
   region and publishes it at 15 Hz.
2. **Plan (1 Hz).** `deepusnav_inference` takes the newest frame, resamples the convex sector into
   the simulator's 75 × 100 mm linear-array window (`fan_rectify.py`), encodes it with the frozen
   V-JEPA 2, and plans with the chosen representation (`model:=atlas`: the atlas and CEM;
   `model:=vjepa`: the world model, one-step greedy on the Jetson). It publishes the plan (the
   action $`a \in [-1, 1]^3`$, the step it means in millimetres, the planner's cost and, for the
   atlas, its belief) as JSON on `/deepusnav/atlas/localisation`, which is what the loop reads
   whichever model drives.
3. **Step.** `auto_jog`, once armed and at least 1 s after its last step, maps the action through
   the calibrated surface basis (`surface_motion.py`) to an in-plane displacement of at most
   4.5 mm and publishes it as one jog in `fr3_link0`. It never commands depth or rotation, and it
   disarms itself on a step (60) or travel (300 mm) budget, three refused jogs, or a sustained
   rise in the atlas's own expected cost.
4. **Guard.** `jog_adapter` accepts the jog only if the pose is fresh (≤ 0.5 s), 0.15 s have passed
   since the last one, the step is finite and small, the target is inside the workspace box and
   the controller is subscribed. It then publishes **measured pose + step** as an absolute target.
5. **Move.** Zenoh carries the target to WS1, where `topic_joint_velocity_controller` tracks it at
   1 kHz through FCI. `fr3_state` publishes the new pose at 100 Hz, and it travels back the same way
   for the next tick.

### Bring-up

In Franka Desk first: unlock the joints, **activate FCI**, and clear any user, emergency or
protective stop.

**WS1**, four terminals, each with `export ROS_DOMAIN_ID=10`:

```bash
# T1 - the robot, inside the Franka container
docker start franka_ros2 && docker exec -it franka_ros2 /bin/bash
export ROS_DOMAIN_ID=10
ros2 launch franka_bringup franka.launch.py robot_ip:=172.31.1.149 \
    controllers_yaml:=/fr3_ws/src/controllers/config/controllers.yaml
# expect: "Successfully connected to robot" ... "update rate is 1000 Hz"

# T2 - the motion controller
ros2 control load_controller --set-state active topic_joint_velocity_controller
ros2 control list_controllers        # franka_robot_state_broadcaster, joint_state_broadcaster,
                                     # topic_joint_velocity_controller: all three active

# T3 - the pose and state topics WS2 reads (/fr3/current_pose, /fr3/joint_states, ...)
ros2 launch fr3_control fr3_state.launch.py

# T4 - the bridge, listening for WS2
zenoh-bridge-ros2dds                 # check with: ss -lntp | grep 7447
```

**WS2**:

```bash
# T1 - the bridge, as a client of WS1
ping 172.31.1.160 && nc -vz 172.31.1.160 7447
ROS_DOMAIN_ID=15 zenoh-bridge-ros2dds -e tcp/172.31.1.160:7447

# T2 - check the link: WS1's topics must now be listed here
ROS_DOMAIN_ID=15 ros2 topic list     # /fr3/current_pose, /joint_states, /tf,
                                     # /topic_joint_velocity_controller/target_pose, ...

# T3 - the deployment: capture, inference, auto-jog, jog adapter, pose throttle, console
source /opt/ros/jazzy/setup.bash
ln -s "$PWD/real_robot/rus_wm" ~/ros2_ws/src/rus_wm
(cd ~/ros2_ws && colcon build --symlink-install --packages-select rus_wm)
source ~/ros2_ws/install/setup.bash
export DEEPUSNAV_ROOT=$PWD ROS_DOMAIN_ID=15
ros2 launch rus_wm deepusnav_console.launch.py model:=atlas    # or: model:=vjepa wm_planner:=greedy

# T4 - one autonomous run: 'a' arms it and starts the recording; 'd' or 'q' stops it
python real_robot/rus_wm/tools/auto_cli.py run
python real_robot/rus_wm/tools/stop.py                          # disarm from anywhere
```

Before the first run: calibrate the surface basis (`tools/axis_probe3.py`), fit the fan
(`tools/fan_fit.py --probe-radius-mm 60 --apply`), and mark the target by holding the probe over
L4 (`tools/mark_target.py`); each run is scored against that pose. The console's STOP MOTION is an
operational stop, not a replacement for the certified emergency stop.

### The two runs

<p align="center"><img src="docs/assets/real_robot.png" width="100%" alt="The rig and the two runs"/></p>

| | Representative atlas | World model |
|---|:---:|:---:|
| Start, along the spine | 70.3 mm | 95.3 mm |
| **Closest along the spine** ↓ | **1.2 mm** | 95.3 mm |
| End, along the spine ↓ | 22.9 mm | 178.0 mm |

Each run's arm and live B-mode, side by side (10× speed):
[representative atlas](docs/assets/real_atlas.mp4) · [world model](docs/assets/real_wm.mp4).

One run per controller: a demonstration, not a statistic. The world model ran its one-step
greedy planner because CEM did not fit the Jetson's time budget, the atlas used a three-frame
belief, and success is measured along the spine; neither corrected the lateral offset.
[`docs/deployment.md`](docs/deployment.md) has the rest: wiring, the expected output of every
bring-up step, the fan fit's geometry, calibration, scoring, and every failure met on the way
with its fix.

## Installation

```bash
git clone https://github.com/JerryPlain/DeepUS-Nav.git && cd DeepUS-Nav
bash setup/setup.sh            # conda env, the package, the V-JEPA 2 source, encoder weights
source activate.sh
python setup/check.py
pytest -q
```

Python 3.10–3.12. The core (anatomy, reslicing, the action space, data preparation) needs only
NumPy and SciPy; PyTorch is imported on the first rendered frame.
[`setup/README.md`](setup/README.md) explains each piece of the runtime. The ROS 2 package
in [`real_robot/rus_wm`](real_robot/rus_wm) builds separately in a ROS 2 Jazzy workspace.

## Reproduce, end to end

Every number in this README comes out of the steps below, in this order. Steps 3–6 need a GPU;
the released [checkpoints](https://github.com/JerryPlain/DeepUS-Nav/releases/tag/weights-v1.0)
(the four predictors, the atlas, the goal set, with checksums in [`checkpoints/`](checkpoints))
let you start at step 6.

| Step | What it produces | Script |
|---|---|---|
| 0 · environment | conda env, the package, V-JEPA 2 source, encoder weights | `setup/setup.sh`, `scripts/data/fetch_encoders.py` |
| 1 · patients | 417 bundles: CT, labels, skin height map, targets | download, or `scripts/data/prepare_patients.py` |
| 2 · split | 292 / 42 / 83 by patient | `scripts/data/make_jepa_split.py` |
| 3 · transitions, latents, coordinates | 8.76 M rendered edges; encoder tokens; canonical $`u`$ of every frame | `generate_transitions.py`, `qc_transitions.py`, `cache_latents.py`, `cache_coordinates.py` |
| 4 · world models | four predictors; the one selected on val | `scripts/train/train_world_model.py`, `scripts/report/select_world_model.py` |
| 5 · representative atlas | 4 × 4 features, metric head and 90,800-frame bank, L4 target, goal set | `train_position_head.py --extract`, `train_metric_head.py`, `atlas_target.py`, `export_goal_set.py` |
| 6 · evaluation | per-episode ledgers on val, then once on test | `scripts/experiments/run_closed_loop.py` |
| 7 · tables, figures, videos | everything under `results/tables` and `docs/assets` | `scripts/report/*` |
| 8 · real robot | the ROS 2 package on the Jetson | [Real robot](#real-robot) |

```bash
# 0 · environment (Python 3.10-3.12)
git clone https://github.com/JerryPlain/DeepUS-Nav.git && cd DeepUS-Nav
bash setup/setup.sh && source activate.sh && python setup/check.py
python scripts/data/fetch_encoders.py                 # DINOv2 ViT-S/14 and V-JEPA 2 ViT-L

# 1-3 · data: download both datasets (see Data above) ...
huggingface-cli download jerryplain13/DeepUS-Nav-Patients    --repo-type dataset --local-dir data
huggingface-cli download jerryplain13/DeepUS-Nav-Transitions --repo-type dataset --local-dir data/out/main
# ... or build them from TotalSegmentator
bash scripts/data/fetch_data.sh totalseg              # 23.6 GB
python scripts/data/prepare_patients.py --cases data_raw/totalsegmentator_v201 \
    --out data/patients --organ-set spine --workers 32
python scripts/data/make_jepa_split.py --patients data/patients --out data/splits
python scripts/data/generate_transitions.py --mode main --subjects train --shard 0/16   # ... to 15/16
python scripts/data/generate_transitions.py --mode main --subjects val
python scripts/data/generate_transitions.py --mode main --subjects test
python scripts/data/qc_transitions.py --root data/out/main/transitions --subjects train
# then, either way: latents and canonical coordinates
python scripts/data/cache_latents.py --mode main --subjects train val test --encoder vjepa2_vitl --device cuda
python scripts/data/cache_latents.py --mode main --subjects train val test --encoder dinov2_vits14 --device cuda
python scripts/data/cache_coordinates.py --mode main --splits train val test

# 4 · world models: two recipes x two encoders, then the choice on val
for enc in vjepa2_vitl dinov2_vits14; do for recipe in dino_wm vjepa2_ac; do
  python scripts/train/train_world_model.py --mode main --encoder $enc --recipe $recipe --branches \
      --save checkpoints/world_models/${enc%%_*}_${recipe}_main.pt
done; done
COMMON="--atlas-dir checkpoints/atlas --window 3 --neighbours 32 --h-mm 10 --goal-radius-mm 15 \
  --goal-k 5 --candidates 8 --chunk 100"
for wm in vjepa2_dino_wm dinov2_dino_wm vjepa2_vjepa2_ac dinov2_vjepa2_ac; do
  python scripts/experiments/run_closed_loop.py --protocol step1-val $COMMON \
      --checkpoint checkpoints/world_models/${wm}_main.pt --policies atlas_goal_image \
      --json results/runs/val/step1_frozen_wm/step1_${wm}_h1__val.json
done
python scripts/report/select_world_model.py results/runs/val/step1_frozen_wm   # -> vjepa2_dino_wm

# 5 · the representative atlas
python scripts/train/train_position_head.py --extract \
    --features results/atlas/features/vjepa2_vitl__grid4x4.npz --latents data/out/main/latents_wm/vjepa2_vitl
python scripts/train/train_metric_head.py --features results/atlas/features/vjepa2_vitl__grid4x4.npz \
    --out results/atlas/heads/vjepa2_vitl__grid4x4__metric.pt   # head + bank + held-out check, one file
python scripts/experiments/atlas_target.py --out results/atlas/target_spine_cpr.json   # mu and s
cp results/atlas/heads/vjepa2_vitl__grid4x4__metric.pt checkpoints/atlas/metric_index.pt
cp results/atlas/target_spine_cpr.json checkpoints/atlas/atlas_target.json
python scripts/atlas/export_goal_set.py --index checkpoints/atlas/metric_index.pt \
    --target checkpoints/atlas/atlas_target.json --out checkpoints/atlas/goal_feats_15mm.npy
# population_frame.json (the motion map A) is written by run_closed_loop.py on first use

# 6 · evaluation: both controllers, the same 3 starts on each of the 83 test patients
python scripts/experiments/run_closed_loop.py --protocol step1-test $COMMON \
    --checkpoint checkpoints/world_models/vjepa2_dino_wm_main.pt \
    --policies retrieval_single_cem atlas_goal_image --json results/eval/closed_loop/test.json

# 7 · tables and figures from the ledgers (CPU, minutes), and the videos
python scripts/report/comparison_table.py --out results/tables/comparison
python scripts/report/full_results.py     --out results/tables/full_results
python scripts/report/plot_results.py     --out docs/assets/results
python scripts/report/record_episode.py --record-dir results/episodes --only s0940:1 -- \
    --protocol step1-test $COMMON --checkpoint checkpoints/world_models/vjepa2_dino_wm_main.pt \
    --policies retrieval_single_cem atlas_goal_image --patients s0940 --episodes 2
python scripts/report/plot_atlas.py --episode results/episodes/retrieval_single_cem__s0940__ep1.npz \
    --out docs/assets/atlas
python scripts/report/render_card.py --episodes results/episodes --font Regular.ttf Bold.ttf --out docs/assets/hero
```

`--protocol` fixes the constants (80 steps, three episodes per patient, horizon 1, 300 CEM
samples, 10 iterations, top 30, seed 0); any flag after it still wins. Every finished episode is
appended to `<json>.episodes.jsonl` before the next starts, so a stopped job resumes where it
was, and `scripts/slurm/` shards the long steps over a Slurm array.
[`docs/reproduce.md`](docs/reproduce.md) walks through the same steps with more on each.

## Repository structure

```
DeepUS-Nav/
├── src/deepusnav/
│   ├── anatomy/           patients, canonical spine frame, skin surface
│   ├── probe/  us/        surface probe model, reslicing, the vendored SonoGym renderer
│   ├── envs/              the closed-loop environment and its metrics
│   ├── models/            world-model predictors, metric head, retrieval
│   ├── atlas/             localisation, belief, integration with the planners
│   └── planner.py         CEM, the cost functions and every policy
├── scripts/               data/  train/  atlas/  experiments/  report/  renderer/  slurm/
├── real_robot/            ROS 2 package (rus_wm) and the two recorded runs
├── results/               per-episode ledgers and the tables generated from them
├── checkpoints/           manifests and checksums of the released weights
├── docs/                  architecture, dataset, deployment, reproduction, figures, demo page
└── tests/                 unit tests, no GPU, data or weights needed
```

## Limitations

- **Simulation.** Ultrasound is rendered from CT with a model-based renderer; real images
  differ in speckle, attenuation and artefacts, and the probe is a rigid linear array on a
  height map with no tissue deformation.
- **A population target.** The goal is where L4 lies on average, not in this patient; its
  across-patient spread bounds what either controller can reach without patient-specific
  information, most of all laterally.
- **Real robot.** One phantom, one run per controller, a convex probe resampled into a linear
  window, translation only (rotation and depth are planned but not commanded).

## Acknowledgements

DeepUS-Nav builds on [SonoGym](https://github.com/SonoGym/SonoGym) (its model-based ultrasound
renderer is vendored under the MIT licence, see
[`src/deepusnav/us/_sonogym_conv.py`](src/deepusnav/us/_sonogym_conv.py)),
[TotalSegmentator](https://github.com/wasserth/TotalSegmentator),
[V-JEPA 2](https://github.com/facebookresearch/vjepa2), [DINOv2](https://github.com/facebookresearch/dinov2)
and [DINO-WM](https://github.com/gaoyuezhou/dino_wm), whose predictor recipes are reimplemented
here with the upstream file and line noted at each choice that is theirs.

## Contributing

Issues and pull requests are welcome. Before opening a pull request, please run

```bash
ruff check . --select E9,F63,F7,F82 && pytest -q
(cd real_robot/rus_wm && PYTHONPATH=. pytest test -q)
```

New functionality should come with a test that runs without patient data or a GPU.

## Citation

If you use DeepUS-Nav or build on its ideas, please cite it:

```bibtex
@software{zhou2026deepusnav,
  author = {Zhou, Shijie},
  title = {{DeepUS-Nav}: Towards Fully Autonomous Robotic Ultrasound Navigation},
  url = {https://github.com/JerryPlain/DeepUS-Nav},
  year = {2026},
}
```

If you cite it, a ⭐ on this repository would be much appreciated. GitHub's **Cite this repository**
button (from [`CITATION.cff`](CITATION.cff)) gives the same reference in other formats.

## License

DeepUS-Nav is released under the [MIT License](LICENSE). The vendored SonoGym renderer keeps
its MIT notice; model weights and patient data are not redistributed here beyond the trained
weights in the release, and TotalSegmentator data stays under CC BY 4.0.

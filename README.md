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

<a href="docs/assets/hero.mp4"><img src="docs/assets/hero.gif" width="100%" alt="An FR3 scanning a CT patient's lumbar spine in simulation, L4 in gold, beside the B-mode it sees, both probes on the spine and their distances to the target"/></a>

<sub>The representative atlas on a test patient built from its CT (L4 in gold, target plane outlined).
Right: the B-mode it sees at each step; where its probe (blue) and the world model's (red, same start)
are on this patient's spine, seen from the back; and both distances to L4. The simulator moves the
probe; the FR3 is drawn around it by inverse kinematics.
<a href="docs/assets/hero.mp4">Full video</a> &middot; <a href="docs/assets/trailer.mp4">both controllers</a>
&middot; the real robot is <a href="#real-robot">below</a>.</sub>

**[Interactive demo](https://jerryplain.github.io/DeepUS-Nav/)** · **[🤗 Datasets](https://huggingface.co/collections/jerryplain13/deepus-nav-6b187a350eb69c71b14a4ee2)** ·
**[Trained weights](https://github.com/JerryPlain/DeepUS-Nav/releases/tag/weights-v1.0)**

If DeepUS-Nav is useful to you, please consider giving it a ⭐ — it helps others find it.

[Task](#the-task) · [Data](#data-built-from-ct-and-why) · [Method](#how-it-works) · [Results](#results) · [Ablations](#ablations) · [Real robot](#real-robot) · [Reproduce](#reproduce-end-to-end) · [Citation](#citation)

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
  millimetres, over an atlas of 90,800 training frames whose probe positions are known.
- **World models done properly.** DINO-WM and V-JEPA 2-AC predictors reimplemented on two
  frozen encoders and selected on validation.
- **Open data, built from CT.** 417 patients and 8.76 M rendered transitions on Hugging Face.
- **Moved unchanged to a real robot.** A Franka FR3 driven over ROS 2 and Zenoh from a live
  Siemens B-mode. Along the spine the atlas closed 70.3 mm to 1.2 mm; the world model drifted
  from 95.3 to 178 mm.

## The task

The controller acts in closed loop. Each step it reads the current frame and moves the probe by
$`a = (\Delta x, \Delta z, \Delta\alpha)`$: at most 3 mm along each surface axis and 0.1 rad in
plane. The goal is the probe pose whose transverse imaging plane cuts L4. An episode is 80 steps
from a random start on the lumbar region, three episodes per patient, with the same three starts
for every controller. The primary metric, **dwell@30**, asks for at least five consecutive steps
within 30 mm of the goal.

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

Both controllers share a frozen **V-JEPA 2 ViT-L** encoder and a **CEM planner**, so whatever
separates their results is the representation.

**The shared loop (model-predictive control).** Every step: encode the current frame; sample
300 candidate actions, score each with the representation's cost, refit a Gaussian to the best
30, repeat 10 times; execute the best action; observe the new frame; plan again. The horizon
is one step: the probe never commits to more than one 3 mm move before it looks again.

**What each controller sees, and what it predicts.** A test patient is a CT, not a set of stored
images: at every step the simulator renders the B-mode at wherever the probe now is. Both
controllers start from the same pose, so their first frame is the same; after that each sees where
its own moves took it. For each candidate move, they predict different things:

| | World model | Representative atlas |
|---|---|---|
| Sees | the current frame, through the frozen encoder | the same |
| Predicts | **what it will see**: the encoder features of the next frame (a feature vector, not an image) | **where it will be**: its 32 guesses of the probe's position on the spine, each moved by the robot's own motion |
| Scores that by | how much it looks like L4: its distance to 1,998 training frames taken near L4 | how far it is from L4: the expected distance of the guesses to the population L4 target |
| Works if | L4 looks different from its neighbours | the guesses are close to the truth |

The first condition does not hold: L3, L4 and L5 look alike in ultrasound
([why appearance is not enough](#why-appearance-is-not-enough)).

### World model: predict what the next view looks like

A predictor $`f_\theta`$ imagines the encoder's tokens after an action,
$`\hat z_{t+1} = f_\theta(z_{t-h+1:t}, a)`$. Two published recipes are reimplemented, DINO-WM
(6 layers, 4-frame history, latent MSE) and V-JEPA 2-AC (24 layers, 8-frame history, L1 plus a
two-step rollout term), each on DINOv2 ViT-S/14 and V-JEPA 2 ViT-L, trained on the 292 training
patients' rollouts and fans. The four were run on validation and **V-JEPA 2 + DINO-WM was
selected** ([Ablations](#ablations)).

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

The atlas asks not *what will I see* but **where am I**, and *where will this action take me*.
Each design choice, and why:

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
   frames with weights $`w_j \propto 1/d_j`$: a set $`\{u_j, w_j\}`$, not one point, so
   neighbours split between L3 and L5 stay two hypotheses.
5. **Motion from the robot, not from the image.** A candidate action's displacement
   $`\Delta x(a)`$ on the skin comes from the robot's own surface model, and the population-mean
   world-to-canonical map $`A`$ moves every hypothesis by $`A\,\Delta x(a)`$. Nothing has to be
   imagined; the probe knows how it moves.
6. **One target for everyone.** $`\mu`$ is the mean canonical position of the training
   patients' *goal poses*: the probe pose whose imaging plane cuts L4. Using the pose rather than
   the vertebra's centroid matters: matching the centroid's surface position leaves L4 more than
   3 mm out of the image plane in 84 % of patients, while the solved pose makes L4 the most visible
   vertebra in 98.3 % of them (63.3 % otherwise).
7. **The cost is the expected distance of the whole belief**, not of its mean, which would sit
   on L4 exactly when the belief splits between L3 and L5:

```math
C_\mathrm{atlas}(a) = \sum_j w_j \,\big\lVert \big(u_j + A\,\Delta x(a) - \mu\big) \odot s \big\rVert
```

8. **Belief over time (optional).** The single-frame posterior can be multiplied along the
   odometry over the last $`K`$ frames, as in Markov localisation. The simulation headline uses
   $`K = 1`$; the real robot used $`K = 3`$.

Each choice is tested in [Ablations](#ablations). [`docs/architecture.md`](docs/architecture.md)
gives the formal definitions, the canonical frame and the metrics.

## Results

83 test patients, three paired episodes each. Patient-level means; paired differences with a
95 % patient-bootstrap interval.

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

- **Both find the region; only the atlas stays on the right vertebra.** Reach rates are
  close, but the world model ends at the target level 30.9 % of the time, barely above random
  actions (28.1 %; random reaches 30 mm in only 9.4 %).
- **A population prior has a floor.** The L4 target itself varies across patients by 19.7 mm
  laterally and 15.2 mm along the spine (s.d.). The atlas's cranio-caudal error is at that
  floor; neither controller corrects the lateral offset.

### Why appearance is not enough

<p align="center"><img src="docs/assets/cost_maps.png" width="100%" alt="True distance, the world model's goal cost and the atlas's cost over one test patient's back"/></p>

<sub>Test patient s0940: every probe position over its lumbar back, at the goal's in-plane angle.
(a) The true distance to the L4 plane. (b) The world model's goal cost of the true frame at each
position: what it would score if it predicted that frame perfectly. (c) The atlas's expected distance
to L4 for that frame. Darker is closer by that measure; gold: L4's outline under the skin; lines: the
two recorded episodes from the same start. On these 925 positions the rank correlation with (a) is
0.36 for the world model and 0.66 for the atlas. <code>scripts/report/plot_cost_maps.py</code></sub>

The world model does not fail because it predicts badly. Even scored on the true next frame, as if
its prediction were perfect, "how much it looks like L4" says little about how far L4 is:

- **It barely tracks the distance.** Over 42 validation patients, the rank correlation between this
  cost and the true distance is 0.26 within a patient; for the atlas's cost it is 0.65
  ([cost landscape](results/runs/val/cost_landscape.md)).
- **Near the target it cannot rank moves.** 10–30 mm from L4, it orders the true outcomes of eight
  candidate moves at chance: AUC 0.509, 95 % CI [0.496, 0.522]
  ([local ranking](results/runs/val/local_ranking.md)).
- **A better goal image makes it worse.** Given this patient's own L4 view as its goal, which no
  bedside has, it reaches dwell@30 in 49.0 % of test episodes, against 71.1 % with the population
  goal.

**The takeaway: to navigate, the probe has to know where it is, not only what it sees.** L3, L4 and
L5 look alike, so a goal defined by appearance is often met one vertebra away (the world model ends
at an adjacent level in 55.8 % of test episodes, the atlas in 34.1 %); a goal defined by position is
not.

### Ablations

dwell@30 (%) ↑ · final error (mm) ↓ · L4 in the final image (%) ↑. Validation (42 patients) unless
marked *test*.

**What the atlas needs.**

| | dwell@30 | final error | L4 in final image |
|---|:---:|:---:|:---:|
| **Representative atlas, three-frame belief** | **73.8** | 43.2 | 63.5 |
| atlas coordinates shuffled | 58.7 | 79.7 | 7.1 |
| motion map shuffled | 42.1 | 77.3 | 28.6 |
| no odometry | 49.2 | 53.5 | 48.4 |
| world model as odometry | 55.6 | 39.3 | 61.1 |
| **Representative atlas, single frame** | 67.5 | **39.4** | **73.0** |
| no metric head (retrieval on raw encoder features) | 65.9 | 48.8 | 58.7 |
| DINOv2 instead of V-JEPA 2 | 64.3 | 39.6 | 73.0 |

- **The anatomical labels are the signal.** With the atlas's coordinates shuffled, the probe
  ends with L4 in view 7 % of the time.
- **So is the robot's own motion.** Without it, or with the motion map shuffled, the belief cannot
  be carried to each candidate's outcome and dwell@30 falls to 42–49 %.
- **The metric head is worth 9 mm** of final error over retrieving on raw encoder features, and the
  atlas does not depend on the encoder: DINOv2 does as well as V-JEPA 2.

**What limits the world model.**

| | dwell@30 | final error | L4 in final image |
|---|:---:|:---:|:---:|
| **Selected: V-JEPA 2 + DINO-WM** | 57.9 | 53.2 | 50.0 |
| DINOv2 + DINO-WM | 36.5 | 56.1 | 38.9 |
| V-JEPA 2 + V-JEPA 2-AC | 29.4 | 57.4 | 39.7 |
| DINOv2 + V-JEPA 2-AC | 26.2 | 68.9 | 11.9 |
| trained to also predict the canonical position (same appearance cost) | **77.8** | **46.9** | **53.2** |
| control: the same head, no gradient into the predictor | 41.3 | 61.9 | 33.3 |
| *test:* selected world model | 71.1 | 49.5 | 47.0 |
| *test:* horizon 3 instead of 1 (41 s per step) | 72.7 | 55.0 | 33.3 |
| *test:* this patient's own L4 image as the goal (not deployable) | 49.0 | 55.0 | 35.3 |

- **Neither more planning nor a better goal fixes it.** Looking three steps ahead costs 6× the time
  and ends farther away; even the patient's own L4 view, which no bedside has, does worse than the
  population goal. The limit is the appearance objective itself.
- **Anatomy helps the world model too.** Trained to also predict where the probe is, with the
  planning cost unchanged, it gains 20 points of dwell@30 (paired 95 % CI +8 to +31); the same head
  without gradient into the predictor does not. Its final error and L4 rate do not improve
  significantly.

**Combining the two** (*test*).

| | dwell@30 | final error | at target level (%) | L4 in final image |
|---|:---:|:---:|:---:|:---:|
| **Representative atlas** | 78.3 | 37.5 | **62.7** | 71.9 |
| atlas, then the world model within 20 mm | 85.1 | 43.6 | 53.0 | 57.0 |
| atlas, then stand still within 20 mm | 65.1 | **33.7** | 53.4 | **78.7** |
| fused cost, atlas + world model (λ = 1) | **85.5** | 42.1 | 60.6 | 60.2 |

Handing over to the world model near the target, or adding its cost, raises dwell@30 but ends
farther away and less often at the target level.

Behaviour cloning on the same features matches the atlas's final error (36.8 mm) but ends with L4
in view 46.0 % of the time against 73.0 %. With 2 mm / 0.05 rad of execution noise per step,
dwell@30 stays at 74.6 % for the atlas and 61.1 % for the world model.

Every table, with all reference policies, sweeps and paired contrasts, is in
[`results/`](results), regenerated from the per-episode ledgers by a script.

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

ROS 2 discovery is scoped by `ROS_DOMAIN_ID`. Rather than put the Jetson inside the 1 kHz robot
graph, and rely on DDS multicast from a Docker container to another machine, each computer keeps
**its own graph** (WS1 in domain 10, WS2 in 15) and
[`zenoh-bridge-ros2dds`](https://github.com/eclipse-zenoh/zenoh-plugin-ros2dds) joins them: each
bridge subscribes to its local topics, carries them over **one TCP connection**, and republishes
them on the other side; services are routed the same way. WS1's bridge listens on TCP **7447** and
WS2's connects to it explicitly (`-e tcp/<WS1>:7447`), since the two do not discover each other
across this switch. To every node the remote topics then look local.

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
   `model:=vjepa`: the world model, one-step greedy on the Jetson), and publishes the action,
   its step in millimetres and the cost on `/deepusnav/atlas/localisation`, whichever model drives.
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

One run per controller: a demonstration, not a statistic. The world model used one-step greedy
planning (CEM did not fit the Jetson's time budget), and success is measured along the spine.
[`docs/deployment.md`](docs/deployment.md) has the wiring, the expected output of every bring-up
step, the fan fit, calibration, scoring, and every failure met on the way with its fix.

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
let you start at step 6. The real robot is set up as in [Bring-up](#bring-up).

```bash
# 0 · environment: Installation above, then both encoders
python scripts/data/fetch_encoders.py                 # DINOv2 ViT-S/14 and V-JEPA 2 ViT-L

# 1-3 · data: download both datasets (commands under Data), or build them from TotalSegmentator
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
python scripts/report/plot_cost_maps.py --patient s0940 --device cuda --out docs/assets/cost_maps
python scripts/report/render_card.py --episodes results/episodes --font Regular.ttf Bold.ttf --out docs/assets/hero
```

`--protocol` fixes the constants (80 steps, three episodes per patient, the CEM settings above,
seed 0); any flag after it still wins. Finished episodes are appended to `<json>.episodes.jsonl`,
so a stopped job resumes, and `scripts/slurm/` shards the long steps over a Slurm array.
[`docs/reproduce.md`](docs/reproduce.md) has more on each step.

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
- **A population target.** The goal is where L4 lies on average, not in this patient, which
  bounds what either controller can reach, most of all laterally.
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

GitHub's **Cite this repository** button (from [`CITATION.cff`](CITATION.cff)) gives the same
reference in other formats.

## License

DeepUS-Nav is released under the [MIT License](LICENSE). The vendored SonoGym renderer keeps
its MIT notice; model weights and patient data are not redistributed here beyond the trained
weights in the release, and TotalSegmentator data stays under CC BY 4.0.

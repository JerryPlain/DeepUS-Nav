<div align="center">

# DeepUS-Nav

**Anatomy-Guided Robotic Ultrasound Navigation for Unseen Patients**

[![Python](https://img.shields.io/badge/python-3.10%E2%80%933.12-3776AB?logo=python&logoColor=white)](#1--install)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org)
[![ROS 2](https://img.shields.io/badge/ROS%202-Jazzy-22314E?logo=ros&logoColor=white)](real_robot/rus_wm)
[![Robot](https://img.shields.io/badge/robot-Franka%20FR3-555555)](docs/deployment.md)
[![Dataset](https://img.shields.io/badge/%F0%9F%A4%97%20datasets-DeepUS--Nav-FFD21E)](https://huggingface.co/collections/jerryplain13/deepus-nav-6b187a350eb69c71b14a4ee2)
[![Tests](https://github.com/JerryPlain/DeepUS-Nav/actions/workflows/ci.yml/badge.svg)](https://github.com/JerryPlain/DeepUS-Nav/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

<a href="docs/assets/hero.mp4"><img src="docs/assets/hero.gif" width="100%" alt="An FR3 navigating to L4 on a CT patient in simulation, beside the B-mode it sees, both probes on the spine and their distances to the target"/></a>

<sub>Simulation, a test patient built from its CT: the arm runs the representative atlas towards L4 (gold). Right: what its
probe sees, where both controllers' probes are on the spine, and their distances to L4.
<a href="docs/assets/hero.mp4">Full video</a>: the arm scanning, the two representations side by side, then this result.</sub>

**[Interactive demo](https://jerryplain.github.io/DeepUS-Nav/)** · **[Explained video](https://jerryplain.github.io/DeepUS-Nav/#video)** · **[🤗 Datasets](https://huggingface.co/collections/jerryplain13/deepus-nav-6b187a350eb69c71b14a4ee2)** ·
**[Weights](https://github.com/JerryPlain/DeepUS-Nav/releases/tag/weights-v1.0)** · **[Both controllers, video](docs/assets/trailer.mp4)**

[Method](#method) · [Data](#data) · [Results](#results) · [Real robot](#real-robot) · [Getting started](#getting-started) · [Citation](#citation)

</div>

A robotic ultrasound probe starts somewhere on the back of a patient it has never seen and must
reach the transverse plane through the **L4** vertebra, with only the live image and its own
motion: no CT, no registration, no picture of the target. DeepUS-Nav compares two
representations on the **same frozen encoder and the same planner**: a **world model**, which
predicts *what the probe will see*, and a **representative atlas**, which predicts *where the
probe will be*.

<p align="center"><img src="docs/assets/overview.png" width="100%" alt="Two representations, one encoder, one planner"/></p>

- **Unseen patients.** On 83 test patients the atlas ends on the target vertebra in 62.7 % of
  episodes, the world model in 30.9 %; it ends 12.8 mm closer and plans 4.6× faster.
- **Anatomy as the representation.** A metric embedding in which distance is millimetres, over
  90,800 training frames whose probe positions are known.
- **Open data, built from CT.** 417 patients and 8.76 M rendered transitions on Hugging Face.
- **On a real robot, nothing retrained.** On a Franka FR3 with a live Siemens B-mode, the atlas
  steered the probe from 70 mm before L4 to 23 mm beyond it; the world model steered it away.
  Stopping at L4 on real images is [still open](real_robot/runs/atlas/README.md).

## Method

**Task.** Each step the controller sees one B-mode frame and moves the probe by at most 3 mm
along each surface axis and 0.1 rad in plane. The goal is the probe pose whose imaging plane cuts
L4. An episode is 80 steps from a random start; it succeeds (**dwell@30**) if the probe stays
within 30 mm of the goal for five consecutive steps.

**One loop, two predictions.** Both controllers run the same loop: encode the frame, score 300
candidate moves and draw again around the best 30 (the cross-entropy method, CEM, 10 iterations),
make the move they settle on, look again. They differ only in what they predict for a move:

| | World model | Representative atlas |
|---|---|---|
| Predicts | **what it will see**: the next frame's encoder features | **where it will be**: 32 guesses of its position on the spine, moved by the robot's own motion |
| Scores that by | how much it looks like L4 (1,998 training frames near L4) | the expected distance of the guesses to the L4 target |
| Works if | L4 looks different from its neighbours | the guesses are close to the truth |

The first condition fails: in ultrasound, L3, L4 and L5 look alike ([evidence](#why-appearance-is-not-enough)).

**The representative atlas.**

<p align="center"><img src="docs/assets/atlas.png" width="100%" alt="The representative atlas: built once from training patients, used at every step"/></p>

<sub>Top: built once from training frames whose probe positions are known. Bottom: the loop run at every step, where the
current frame is looked up once and its 32 guesses are moved by each candidate action.</sub>

| Design | Why |
|---|---|
| Frozen V-JEPA 2 encoder | compares what is in an image, not its speckle and brightness: 37.6 mm off instead of 65.3 mm by chance |
| 4 × 4 grid of its tokens | averages speckle away, keeps where the bone surfaces are |
| Metric head: embedding distance = anatomical mm | the encoder knows what an image looks like, not where it was taken: 27.4 mm instead of 37.6 mm |
| Look-up instead of one predicted place | answers only with places where training patients were; a regressor would average L3 and L5 into a false L4 (32.7 mm) |
| 90,800 atlas frames with known positions | 227 patients, so that a new one finds similar anatomy |
| 32 guesses, not one point | a split between L3 and L5 stays split |
| Motion from the robot's own odometry | nothing has to be imagined |
| Cost: expected distance of all guesses | the mean of a split belief would sit on L4 |

The world models reimplement DINO-WM and V-JEPA 2-AC on DINOv2 and V-JEPA 2 encoders; V-JEPA 2 +
DINO-WM was selected on validation. Formulas and every setting: [`docs/architecture.md`](docs/architecture.md).

## Data

Real scans cannot give the exact anatomical position of every frame, or what several different
moves would show from the same state. A CT can, so the data is rendered from public CT:

- **417 patients** from TotalSegmentator with all of L1–L5, split **by patient**: 292 / 42 / 83.
- **8.76 M transitions**: random-walk rollouts to train the world models, and 8-move
  counterfactual fans to build the atlas and to judge actions; imaging randomised per frame.

<p align="center"><img src="docs/assets/dataset.png" width="100%" alt="A patient from CT, a rollout and a counterfactual fan"/></p>

| Dataset | Contents | Size |
|---|---|---|
| [🤗 **DeepUS-Nav-Patients**](https://huggingface.co/datasets/jerryplain13/DeepUS-Nav-Patients) | CT at 1.5 mm, labels, back surface, L1–L5 targets, the split | 38 GB |
| [🤗 **DeepUS-Nav-Transitions**](https://huggingface.co/datasets/jerryplain13/DeepUS-Nav-Transitions) | rendered transitions with probe states and true distances | 69 GB |

How each step is built, and the file layout: [`docs/dataset.md`](docs/dataset.md).

## Results

### Main results

**Simulation.** 83 unseen test patients, three paired episodes each (same starts for both).
Patient-level means; Δ with a 95 % patient-bootstrap interval.

| | World model | Representative atlas | Δ [95 % CI] |
|---|:---:|:---:|:---:|
| dwell@30, primary (%) ↑ | 71.1 | **78.3** | +7.2 [+0.8, +14.1] |
| 30-mm reach (%) ↑ | 75.3 | 81.7 | +6.4 [−1.2, +14.3] |
| Final error (mm) ↓ | 49.5 | **37.5** | −12.8 [−17.4, −8.0] |
| At target level (%) ↑ | 30.9 | **62.7** | +31.7 [+23.7, +39.8] |
| L4 in final image (%) ↑ | 47.0 | **71.9** | +24.9 [+17.3, +32.5] |
| Cranio-caudal error (mm) ↓ | 26.9 | **14.2** | −12.8 [−16.2, −9.2] |
| Lateral error (mm) ↓ | 34.2 | **27.8** | −6.4 [−11.4, −1.4] |
| Time per step (s) ↓ | 6.72 | **1.45** | |

<p align="center"><img src="docs/assets/results.png" width="100%" alt="Distance to L4 over the 80 steps on 83 unseen patients: medians with interquartile ranges"/></p>

- **Both find the region; only the atlas stays on the right vertebra.** The world model ends at
  the target level about as often as random actions (30.9 % vs 28.1 %).
- **The atlas's cranio-caudal error (14.2 mm) is at the floor** set by how much L4 itself varies
  between patients (15.2 mm s.d.); neither controller corrects the lateral offset.

**Real robot.** Franka FR3 over a lumbar-spine phantom, live Siemens B-mode, both models
unchanged from simulation. One run each: a demonstration, not a statistic.

<p align="center"><img src="docs/assets/real_robot.png" width="100%" alt="The rig, and the place of the probe along the spine in the two runs"/></p>

| Place along the spine | Representative atlas | World model |
|---|:---:|:---:|
| Start | 70.3 mm before L4 | 95.3 mm before L4 |
| End | **22.9 mm beyond L4** | 178.0 mm before L4 |

**Neither controller finds L4 on the phantom yet.** Both have only seen simulated images. The
world model moves away from L4. The atlas run passes it without stopping, and its own estimate of
the distance does not follow the probe ([what the log shows](real_robot/runs/atlas/README.md)).

Videos, arm and live B-mode side by side (10×): [atlas](docs/assets/real_atlas.mp4) · [world model](docs/assets/real_wm.mp4).

### Why appearance is not enough

<p align="center"><img src="docs/assets/cost_maps.png" width="100%" alt="True distance, the world model's goal cost and the atlas's cost over one test patient's back"/></p>

<sub>Every probe position over test patient s0940's back, scored three ways: the true distance to L4, the world model's
score of the <i>true</i> frame (a perfect prediction), and the atlas's cost. Darker = closer by that measure; gold: L4.
Rank correlation with the true distance: world model 0.36, atlas 0.66. <code>scripts/report/plot_cost_maps.py</code></sub>

The world model does not fail because it predicts badly; "looks like L4" itself says little about
where L4 is:

| Test | World model's appearance score | Source |
|---|---|---|
| Tracks the true distance? (42 val patients) | rank correlation 0.26 (atlas 0.65) | [cost landscape](results/runs/val/cost_landscape.md) |
| Ranks 8 moves 10–30 mm from L4? | AUC 0.509, chance level | [local ranking](results/runs/val/local_ranking.md) |
| Better with the patient's own L4 image as goal? | worse: dwell@30 49.0 % vs 71.1 % | [test table](results/tables/full_results.md) |

**Takeaway: to navigate, the probe has to know where it is, not only what it sees.**

### Ablations

Validation (42 patients) unless marked *test*. dwell@30 (%) ↑ · final error (mm) ↓ · L4 in the
final image (%) ↑.

**What the atlas needs.** Its anatomical labels and the robot's own motion carry the result.

| | dwell@30 | final error | L4 in final image |
|---|:---:|:---:|:---:|
| **Representative atlas, three-frame belief** | **73.8** | 43.2 | 63.5 |
| atlas coordinates shuffled | 58.7 | 79.7 | 7.1 |
| motion map shuffled | 42.1 | 77.3 | 28.6 |
| no odometry | 49.2 | 53.5 | 48.4 |
| world model as odometry | 55.6 | 39.3 | 61.1 |
| **Representative atlas, single frame** | 67.5 | **39.4** | **73.0** |
| no metric head (raw encoder features) | 65.9 | 48.8 | 58.7 |
| DINOv2 instead of V-JEPA 2 | 64.3 | 39.6 | 73.0 |

**What limits the world model.** Not the encoder, the horizon or the goal image: the appearance
objective. Teaching it where the probe is raises dwell@30.

| | dwell@30 | final error | L4 in final image |
|---|:---:|:---:|:---:|
| **Selected: V-JEPA 2 + DINO-WM** | 57.9 | 53.2 | 50.0 |
| DINOv2 + DINO-WM | 36.5 | 56.1 | 38.9 |
| V-JEPA 2 + V-JEPA 2-AC | 29.4 | 57.4 | 39.7 |
| DINOv2 + V-JEPA 2-AC | 26.2 | 68.9 | 11.9 |
| also trained to predict the position (same cost) | **77.8** | **46.9** | **53.2** |
| control: that head without gradient into the predictor | 41.3 | 61.9 | 33.3 |
| *test:* selected world model | 71.1 | 49.5 | 47.0 |
| *test:* horizon 3 instead of 1 (6× slower) | 72.7 | 55.0 | 33.3 |
| *test:* the patient's own L4 image as goal | 49.0 | 55.0 | 35.3 |

**Combining the two** (*test*). Adding the world model raises dwell@30 but ends farther away and
less often at the target level.

| | dwell@30 | final error | at target level | L4 in final image |
|---|:---:|:---:|:---:|:---:|
| **Representative atlas** | 78.3 | 37.5 | **62.7** | 71.9 |
| atlas, then the world model within 20 mm | 85.1 | 43.6 | 53.0 | 57.0 |
| atlas, then stand still within 20 mm | 65.1 | **33.7** | 53.4 | **78.7** |
| fused cost, atlas + world model | **85.5** | 42.1 | 60.6 | 60.2 |

All tables, reference policies, sweeps and paired tests: [`results/`](results), each regenerated
from the per-episode ledgers by a script.

## Real robot

<p align="center"><img src="docs/assets/system.png" width="100%" alt="The two workstations, the Zenoh link, and how a move and the arm's pose travel"/></p>

- **WS2 (Jetson)** does all the thinking: grabs the scanner's image, resamples the convex sector
  into the simulator's 75 × 100 mm window ([too small in both recorded runs, corrected
  since](docs/deployment.md#from-a-convex-sector-to-the-atlass-window)), plans once per second and
  guards every step.
- **WS1 (robot PC)** runs `franka_ros2` and tracks each target pose at 1 kHz.
- **Two ROS 2 graphs, one link.** Each machine keeps its own domain (15 and 10); a Zenoh bridge
  carries only the topics that cross, over a single TCP connection.

Wiring, calibration, the full topic list and troubleshooting: [`docs/deployment.md`](docs/deployment.md).

## Getting started

From simulation to the real robot, one step at a time. Steps 3–5 need a CUDA GPU.

#### 1 · Install

```bash
git clone https://github.com/JerryPlain/DeepUS-Nav.git && cd DeepUS-Nav
bash setup/setup.sh && source activate.sh     # conda env, the package, both frozen encoders
python setup/check.py && pytest -q
```

#### 2 · Data and weights

```bash
huggingface-cli download jerryplain13/DeepUS-Nav-Patients --repo-type dataset --local-dir data
bash scripts/data/fetch_weights.sh --main     # the selected world model and the atlas, 0.4 GB
```

#### 3 · Run both controllers in simulation

```bash
python scripts/experiments/run_closed_loop.py --protocol step1-test --atlas-dir checkpoints/atlas \
    --checkpoint checkpoints/world_models/vjepa2_dino_wm_main.pt \
    --policies retrieval_single_cem atlas_goal_image --json results/eval/test.json
```

All 83 test patients; add `--patients s0940 --episodes 1` for a single episode. A stopped run
resumes where it was.

#### 4 · Regenerate the tables and figures (CPU, minutes)

```bash
python scripts/report/comparison_table.py --out results/tables/comparison
python scripts/report/plot_results.py --out docs/assets/results
```

These read the per-episode ledgers shipped in [`results/`](results), the ones behind every number
above, so they need neither a GPU nor step 3.

#### 5 · Train from scratch (optional)

```bash
huggingface-cli download jerryplain13/DeepUS-Nav-Transitions --repo-type dataset --local-dir data/out/main
python scripts/data/cache_latents.py --mode main --subjects train val test --encoder vjepa2_vitl --device cuda
python scripts/train/train_world_model.py --mode main --encoder vjepa2_vitl --recipe dino_wm --branches \
    --save checkpoints/world_models/vjepa2_dino_wm_main.pt
```

Building the data from TotalSegmentator, the other world models and the atlas:
[`docs/reproduce.md`](docs/reproduce.md).

#### 6 · Run on the robot

One terminal per line. First activate FCI in Franka Desk.

```bash
# WS1, robot PC: inside the franka_ros2 container, ROS_DOMAIN_ID=10
ros2 launch franka_bringup franka.launch.py robot_ip:=<FCI address> \
    controllers_yaml:=/fr3_ws/src/controllers/config/controllers.yaml
ros2 control load_controller --set-state active topic_joint_velocity_controller
ros2 launch fr3_control fr3_state.launch.py
zenoh-bridge-ros2dds                                       # listens on TCP 7447

# WS2, Jetson: real_robot/rus_wm built in a ROS 2 Jazzy workspace,
# export DEEPUSNAV_ROOT=$PWD ROS_DOMAIN_ID=15
zenoh-bridge-ros2dds -e tcp/<WS1 address>:7447
ros2 launch rus_wm deepusnav_console.launch.py model:=atlas  # or model:=vjepa wm_planner:=greedy
python real_robot/rus_wm/tools/auto_cli.py run              # 'a' arms a run, 'd' stops it
```

Calibrate first (surface axes, fan, target): [`docs/deployment.md`](docs/deployment.md) § 7. The
console's STOP MOTION is not a replacement for the certified emergency stop.

## Repository structure

```
DeepUS-Nav/
├── src/deepusnav/     anatomy, probe and renderer, environment, models, atlas, planner
├── scripts/           data/  train/  atlas/  experiments/  report/  slurm/
├── real_robot/        ROS 2 package (rus_wm) and the two recorded runs
├── results/           per-episode ledgers and the tables generated from them
├── checkpoints/       manifests and checksums of the released weights
├── docs/              architecture, dataset, deployment, reproduction, demo page
└── tests/             unit tests: no GPU, data or weights needed
```

## Limitations

- **Simulation**: ultrasound rendered from CT, a rigid linear array, no tissue deformation.
- **A population target**: where L4 lies on average, not in this patient, most of all laterally.
- **Real robot**: one phantom, one run per controller, translation only.

## Citation

```bibtex
@software{zhou2026deepusnav,
  author = {Zhou, Shijie},
  title  = {{DeepUS-Nav}: Anatomy-Guided Robotic Ultrasound Navigation for Unseen Patients},
  url    = {https://github.com/JerryPlain/DeepUS-Nav},
  year   = {2026},
}
```

If DeepUS-Nav is useful to you, a ⭐ helps others find it. Issues and pull requests are welcome.

## Acknowledgements and license

Built on [SonoGym](https://github.com/SonoGym/SonoGym) (its renderer is vendored under MIT),
[TotalSegmentator](https://github.com/wasserth/TotalSegmentator),
[V-JEPA 2](https://github.com/facebookresearch/vjepa2), [DINOv2](https://github.com/facebookresearch/dinov2)
and [DINO-WM](https://github.com/gaoyuezhou/dino_wm). Code under the [MIT License](LICENSE);
TotalSegmentator data stays under CC BY 4.0.

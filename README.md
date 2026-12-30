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

<a href="docs/assets/hero.mp4"><img src="docs/assets/hero.gif" width="100%" alt="Simulation of a Franka FR3 that moves an ultrasound probe towards L4 on the back of a test patient, with the ultrasound image of the probe, the positions of both controllers' probes on the spine and their distances to L4"/></a>

<sub>Simulation with a test patient that was built from a CT scan. The Representative Atlas moves the probe towards L4 (gold). On the
right are the ultrasound image, the probes of both controllers on the spine, and their distances to L4. The
<a href="docs/assets/hero.mp4">full video</a> also shows the arm while it scans and the two representations side by side.</sub>

**[Interactive demo](https://jerryplain.github.io/DeepUS-Nav/)** · **[Video with explanation](https://jerryplain.github.io/DeepUS-Nav/#video)** · **[🤗 Datasets](https://huggingface.co/collections/jerryplain13/deepus-nav-6b187a350eb69c71b14a4ee2)** ·
**[Weights](https://github.com/JerryPlain/DeepUS-Nav/releases/tag/weights-v1.0)** · **[Video of both controllers](docs/assets/trailer.mp4)**

[Motivation](#motivation) · [Method](#method) · [Data](#data) · [Results](#results) · [Real robot](#real-robot) · [Limitations](#limitations) · [Getting started](#getting-started) · [Citation](#citation)

</div>

DeepUS-Nav controls a robot arm that moves an ultrasound probe over the back of a patient to a chosen
vertebra, here the fourth lumbar vertebra (**L4**). The robot has never seen this patient before. It has
no CT scan and no picture of the target, so it can only use the live ultrasound image and its own motion.

This is difficult because neighbouring vertebrae look almost the same in ultrasound. The
**Representative Atlas**, the method of this project, therefore estimates where on the spine the probe
is. It compares the live image with 90,800 simulated images of 227 other patients. The position of each of
these images on the spine is known, so the most similar ones show where the probe could be. We test this
method against a **world model**, which predicts what the probe would see after a move and looks for images
that resemble L4.

<p align="center"><img src="docs/assets/overview.png" width="100%" alt="Overview of both controllers. The frozen V-JEPA 2 encoder reads the ultrasound image. The world model predicts the features of the next image and compares them with L4. The Representative Atlas looks up 32 of 90,800 images and computes the expected distance of their positions to L4. The same CEM planner uses either cost. On the right are the positions of the stored images around the average position of L4."/></p>

The main results are:

- In simulation, the probe ends on the right vertebra in 62.7 % of the episodes with the Representative
  Atlas and in 30.9 % with the world model. Both were tested on the same 83 new patients.
- With the Representative Atlas, the probe also ends closer to L4 (37.5 mm away instead of 49.5 mm).
  Planning a step is 4.6 times faster.
- Both controllers also ran on a real Franka FR3 with a live Siemens scanner and a phantom of the lumbar
  spine, without retraining. The Representative Atlas steered the probe from 70 mm before L4 to 23 mm
  beyond it, while the world model steered it away. Stopping at L4 on real images is
  [still open](real_robot/runs/atlas/README.md).
- The dataset is public. It was simulated from the CT scans of 417 patients and contains 8.76 million
  moves with the images before and after each of them.

## Motivation

Finding one vertebra by ultrasound needs a trained operator, and a robot at the bedside has no scan of the
patient to guide it. To choose a good move, it has to predict what each possible move leads to.

One way is to predict the next image with a world model, as in
[DINO-WM](https://github.com/gaoyuezhou/dino_wm) and
[V-JEPA 2-AC](https://github.com/facebookresearch/vjepa2), and to compare it with the goal. This works if
the goal looks different from its surroundings, but the vertebrae next to L4 look almost the same.

The other way is to predict the position of the probe. This can be learned from other patients if the exact
position of every image is known, which is the case for images that are simulated from CT scans. DeepUS-Nav
builds both kinds of controller from the same parts and compares them.

## Method

### Task

At every step, the controller receives one ultrasound image (*B-mode*). It moves the probe by at most 3 mm
along each of the two axes of the skin surface and turns it by at most 0.1 rad in the same plane. There is no
registration between the robot and the patient.

The goal is the pose in which the image plane of the probe cuts L4. An episode has 80 steps and starts at a
random position on the lower back. It is a success if the probe stays within 30 mm of the goal for at least
five steps in a row, and the share of successful episodes is called **dwell@30**.

### Control loop

Both controllers repeat the same four steps:

1. The image encoder V-JEPA 2 turns the live image into *features*, numbers that describe what the image
   shows. It is *frozen*, which means that it is used as published.
2. The planner draws 300 possible moves. The controller predicts what each of them leads to and computes a
   cost.
3. The planner keeps the best 30 moves and draws new ones around them. After ten rounds of this
   *cross-entropy method* (CEM), it has settled on one move.
4. The robot makes this move, and the next image is taken.

They only differ in the prediction and in the cost that follows from it:

| | World model | Representative Atlas |
|---|---|---|
| Prediction | what the probe will see, as the encoder features of the next image | where the probe will be, as 32 guesses of its position on the spine, shifted by the robot's own motion |
| Cost of a move | how much the predicted image differs from images of L4 (1,998 training images taken near L4) | the expected distance of the guesses to L4 |
| Condition | L4 has to look different from its neighbours | the guesses have to be close to the true position |

For the world model, this condition is not met, because L3, L4 and L5 look alike in ultrasound
([measurements](#image-similarity-and-distance-to-l4)).

### Representative Atlas

The Representative Atlas is built once from the simulated images of the training patients. A small network
turns the features of every image into 32 numbers, which are stored together with the position of the image
on the spine. The positions use one common coordinate system, in which every spine is straightened and
brought to the same length.

During the navigation, the live image is turned into 32 numbers as well, and the 32 stored images with the
most similar numbers are looked up. Their positions are 32 guesses of where the probe is. The robot can
calculate how far each possible move would shift the probe, so the guesses are shifted by the same amount. It
then makes the move after which their average distance to L4 is smallest.

In the animation at the top, for example, both controllers start 68 mm away from L4. After 21 steps, the
distance is 21.5 mm with the Representative Atlas and 56.2 mm with the world model.

<p align="center"><img src="docs/assets/atlas.png" width="100%" alt="Flow chart of the Representative Atlas. Built once: training images with probe positions, frozen V-JEPA 2 encoder, metric head, and the 90,800 stored embeddings and positions. At every step: current image, the same encoder and head, look-up of the 32 nearest images, shift of the guesses by each possible move, and choice of the move with the smallest expected distance to L4."/></p>

<sub>Top: the Representative Atlas is built once from training images with known positions. Bottom: the loop that runs at every step,
in which each possible move shifts the 32 guesses.</sub>

| Part | Why it is needed |
|---|---|
| V-JEPA 2 encoder | Two scans of the same position differ in almost every pixel, because the speckle, the brightness and the body are different. The encoder describes what is in the image instead. A look-up with its features alone is 37.6 mm off, compared with 65.3 mm by chance. |
| 4 × 4 grid | The encoder returns features for 16 × 16 patches of the image. Averaging them to a 4 × 4 grid removes speckle and keeps where the bone surfaces are. |
| Metric head | The features describe how an image looks, but they do not tell where it was taken. A small network therefore maps them to 32 numbers. It is trained so that the distance between the numbers of two images equals the distance between their positions, in millimetres. The error falls from 37.6 to 27.4 mm. |
| Look-up of the nearest images (*k-NN retrieval*) | A network that predicts a single position would average L3 and L5 to a false L4, and it is 32.7 mm off. The look-up only returns positions at which training patients were scanned. |
| 90,800 images of 227 patients | With images of many patients, a similar anatomy can be found for a new one. |
| 32 guesses | If some of the similar images come from L3 and others from L5, both possibilities are kept. |
| Odometry | The robot measures its own motion, so it can calculate how a move shifts the guesses. No network has to predict this. |
| Expected distance as the cost | The average position of guesses at L3 and L5 is L4, so the probe would seem to be at the target already. The average of their distances to L4 shows that it is not. |

<sub>The errors are median distances between the estimated and the true position, over 71,712 single images of the 83 test patients. For
this measurement, the look-up returned the weighted average of the positions of the 8 nearest images.</sub>

### World model

For the comparison, we reimplemented two published world models, DINO-WM and V-JEPA 2-AC, each with two
encoders (DINOv2 and V-JEPA 2). DINO-WM with V-JEPA 2 was the best of the four on the validation patients, so
it is the world model in all comparisons. Because there is no picture of L4 for a new patient, the goal consists
of 1,998 training images that were taken near L4 in other patients. The cost of a move is the distance between
the predicted image and the five most similar ones.

The formulas and all settings are in [`docs/architecture.md`](docs/architecture.md).

## Data

The data had to be simulated, because scans of real patients give neither the exact position of every image
nor the images that several different moves from the same position would show. With a CT scan, an ultrasound
image can be simulated for any position of the probe.

We used 417 patients of the public CT dataset
[TotalSegmentator](https://github.com/wasserth/TotalSegmentator) whose scans contain all lumbar vertebrae
(L1–L5). They are split by patient into training, validation and test sets (292 / 42 / 83). From their scans,
we simulated 8.76 million *transitions*, each consisting of an image, a move and the image after the move. The
settings of the simulated scanner vary at random. There are two kinds of transitions:

- *Rollouts* are random walks of the probe over the back, on which the world models are trained.
- *Counterfactual fans* show what eight different moves from the same position lead to. The Representative
  Atlas is built from them. They are also used to train the world models and to measure how well a method
  ranks moves.

<p align="center"><img src="docs/assets/dataset.png" width="100%" alt="Left: CT scan of a patient in which L1 to L5 are marked, L4 in gold. Middle: five simulated ultrasound images from a random walk of 50 steps. Right: a counterfactual fan, with the image at one position in the centre and the images after eight different moves around it."/></p>

| Dataset | Contents | Size |
|---|---|---|
| [🤗 **DeepUS-Nav-Patients**](https://huggingface.co/datasets/jerryplain13/DeepUS-Nav-Patients) | CT at 1.5 mm, labels, back surface, L1–L5 targets, the split | 38 GB |
| [🤗 **DeepUS-Nav-Transitions**](https://huggingface.co/datasets/jerryplain13/DeepUS-Nav-Transitions) | rendered transitions with probe states and true distances | 69 GB |

[`docs/dataset.md`](docs/dataset.md) describes how the datasets were built and how the files are organised.

## Results

### Main results

#### Simulation

Both controllers were tested on the 83 test patients, in three episodes per patient with the same starting
positions.

| | World model | Representative Atlas | Δ [95 % CI] |
|---|:---:|:---:|:---:|
| Success, dwell@30 (%) ↑ | 71.1 | **78.3** | +7.2 [+0.8, +14.1] |
| Comes within 30 mm of L4 (%) ↑ | 75.3 | 81.7 | +6.4 [−1.2, +14.3] |
| Final distance to L4 (mm) ↓ | 49.5 | **37.5** | −12.8 [−17.4, −8.0] |
| Ends on the right vertebra (%) ↑ | 30.9 | **62.7** | +31.7 [+23.7, +39.8] |
| L4 in final image (%) ↑ | 47.0 | **71.9** | +24.9 [+17.3, +32.5] |
| Error along the spine (mm) ↓ | 26.9 | **14.2** | −12.8 [−16.2, −9.2] |
| Error to the side (mm) ↓ | 34.2 | **27.8** | −6.4 [−11.4, −1.4] |
| Time per step (s) ↓ | 6.72 | **1.45** | |

<sub>↑ higher is better, ↓ lower is better. Success is the primary measure. Δ: Representative Atlas minus world model, with a 95 %
confidence interval from a bootstrap over the patients. The values are averages over the patients, except for the final distance
(average over the episodes, with Δ from the median of each patient) and the time (median). The second row only counts episodes that
start more than 30 mm away. All measures are defined in <a href="docs/architecture.md#metrics"><code>docs/architecture.md</code></a>, where
rows 2 to 4 are called Reach30, Final error and At target level.</sub>

<p align="center"><img src="docs/assets/results.png" width="100%" alt="Median distance to L4 over the 80 steps on the 83 test patients, with interquartile ranges. The Representative Atlas ends at 34.5 mm and the world model at 48.1 mm. Random moves end at about 70 mm."/></p>

<sub>The lines are medians over the patients, and the bands are interquartile ranges. For reference, <i>oracle geometry</i> is told where
the goal is and moves straight to it.</sub>

Both controllers bring the probe into the region around L4, but they differ in where it ends. With the world
model, it ends on the right vertebra about as often as with random moves (30.9 % and 28.1 %). The median distance
of both controllers rises again after about 20 to 30 steps, with the world model almost to its value at the start.

The remaining error of the Representative Atlas along the spine (14.2 mm) is about as large as the variation
of L4 between patients (15.2 mm, standard deviation). The method aims at the average position of L4, so this
error can hardly become smaller. Neither controller corrects the error to the side.

#### Runs on the real robot

Both controllers also ran on a Franka FR3 over a phantom of the lumbar spine, with a live Siemens scanner and
with the models unchanged from the simulation. There was one run with each, so this is a demonstration and no
statistical comparison. The Representative Atlas planned with CEM and combined the guesses from the last three
images. The world model compared only eight possible moves, one step ahead, because its CEM plan takes more than
15 minutes on the robot's computer.

<p align="center"><img src="docs/assets/real_robot.png" width="100%" alt="Left: the Franka FR3 holds the ultrasound probe over the phantom, next to the scanner. Right: the position of the probe along the spine over time. With the Representative Atlas it starts 70.3 mm before L4, passes L4 and ends 22.9 mm beyond it. With the world model it moves from 95.3 mm to 178.0 mm away from L4."/></p>

| Position along the spine | Representative Atlas | World model |
|---|:---:|:---:|
| Start | 70.3 mm before L4 | 95.3 mm before L4 |
| End | **22.9 mm beyond L4** | 178.0 mm before L4 |

With the Representative Atlas, the probe moves along the spine towards L4 and passes it. With the world model,
it moves away from L4. The Representative Atlas does not stop at L4 yet, and its own estimate of the distance
does not follow the probe ([what the log shows](real_robot/runs/atlas/README.md)). Both controllers have only
seen simulated images.

Videos of the arm and the live image side by side (10×):
[Representative Atlas](docs/assets/real_atlas.mp4) · [world model](docs/assets/real_wm.mp4)

### Image similarity and distance to L4

The cost of the world model is only useful if an image that looks more like L4 was also taken closer to L4. To
test this, we computed the cost for the *true* image at each position, as if every prediction were perfect.

<p align="center"><img src="docs/assets/cost_maps.png" width="100%" alt="Three maps of the back of test patient s0940: the true distance to L4, the cost of the world model, and the cost of the Representative Atlas. The paths of the two controllers in one episode are drawn on each map."/></p>

<sub>Every probe position over the back of test patient s0940, with the true distance to L4 (left), the cost of the world model for the
<i>true</i> image (middle) and the cost of the Representative Atlas (right). Darker means closer, and L4 is marked in gold. The rank
correlation with the true distance is 0.36 for the world model and 0.66 for the Representative Atlas. The figure is made by
<code>scripts/report/plot_cost_maps.py</code>.</sub>

| Test | Result for the cost of the world model | Source |
|---|---|---|
| Agreement with the true distance to L4 (42 validation patients) | rank correlation of 0.26, compared with 0.65 for the Representative Atlas | [cost landscape](results/runs/val/cost_landscape.md) |
| Ranking of 8 moves at a distance of 10–30 mm from L4 | AUC of 0.509, which is chance level | [local ranking](results/runs/val/local_ranking.md) |
| Navigation with the patient's own L4 image as the goal | dwell@30 of 49.0 %, compared with 71.1 % with images of other patients | [test table](results/tables/full_results.md) |

The similarity of an image to L4 therefore says little about where L4 is. Better predictions would not change
this, so the robot needs an estimate of its position to navigate.

### Ablations

Each ablation changes one part of a controller. The rows marked *test* and the last table use the 83 test
patients, and all other rows use the 42 validation patients. Distances are in mm, and all other values are in %.

#### Parts of the Representative Atlas

The stored positions and the robot's own motion matter most. The first group of rows changes a variant that
combines the guesses from the last three images (a *three-frame belief*), and the second group changes the
controller of the main results, which only uses the current image. The *motion map* translates a movement of the
robot into a shift on the spine.

| | dwell@30 ↑ | final distance ↓ | L4 in final image ↑ |
|---|:---:|:---:|:---:|
| **Representative Atlas, three frames** | **73.8** | 43.2 | 63.5 |
| stored positions shuffled | 58.7 | 79.7 | 7.1 |
| motion map shuffled | 42.1 | 77.3 | 28.6 |
| no odometry, single frame | 49.2 | 53.5 | 48.4 |
| world model instead of odometry | 55.6 | 39.3 | 61.1 |
| **Representative Atlas, single frame** | 67.5 | **39.4** | **73.0** |
| no metric head | 65.9 | 48.8 | 58.7 |
| DINOv2 instead of V-JEPA 2 | 64.3 | 39.6 | 73.0 |

#### Variants of the world model

The world model is limited by its cost, which only measures how similar an image is to L4. Another encoder, a
*horizon* of three planned moves instead of one (6 times slower) or the patient's own L4 image as the goal
brought no clear improvement. When the model was also trained to predict the position of the probe, dwell@30 rose
from 57.9 to 77.8 % with the same cost. In a control experiment, the position was predicted as well but could not
influence the rest of the model, and dwell@30 did not rise.

| | dwell@30 ↑ | final distance ↓ | L4 in final image ↑ |
|---|:---:|:---:|:---:|
| **V-JEPA 2 + DINO-WM (selected)** | 57.9 | 53.2 | 50.0 |
| DINOv2 + DINO-WM | 36.5 | 56.1 | 38.9 |
| V-JEPA 2 + V-JEPA 2-AC | 29.4 | 57.4 | 39.7 |
| DINOv2 + V-JEPA 2-AC | 26.2 | 68.9 | 11.9 |
| also trained to predict the position | **77.8** | **46.9** | **53.2** |
| control: without influence on the model | 41.3 | 61.9 | 33.3 |
| *test:* selected model | 71.1 | 49.5 | 47.0 |
| *test:* horizon 3 instead of 1 | 72.7 | 55.0 | 33.3 |
| *test:* own L4 image as the goal | 49.0 | 55.0 | 35.3 |

#### Combination of both

We combined the two controllers in two ways. Either the world model takes over as soon as the Representative Atlas
estimates less than 20 mm to L4, or the costs of both are added. This raises dwell@30, but the probe ends farther
away from L4 and less often on the right vertebra.

| | dwell@30 ↑ | final distance ↓ | right vertebra ↑ | L4 in final image ↑ |
|---|:---:|:---:|:---:|:---:|
| **Representative Atlas** | 78.3 | 37.5 | **62.7** | 71.9 |
| until 20 mm, then the world model | 85.1 | 43.6 | 53.0 | 57.0 |
| until 20 mm, then stand still | 65.1 | **33.7** | 53.4 | **78.7** |
| costs of both added | **85.5** | 42.1 | 60.6 | 60.2 |

<sub>The first row uses a single frame, and the other rows use three.</sub>

All tables, reference policies, sweeps and paired tests are in [`results/`](results). Each table is generated by a
script from the logs of the individual episodes.

## Real robot

<p align="center"><img src="docs/assets/system.png" width="100%" alt="Diagram of the system. WS2, a Jetson, captures the image of the Siemens scanner, encodes it, plans a move once a second and sends a target pose. WS1, the robot PC, tracks this pose at 1 kHz, moves the Franka FR3 and sends back the pose of the arm. The two computers are connected by Zenoh over one TCP link."/></p>

The work is divided between two computers:

- WS2, an NVIDIA Jetson, captures the image of the scanner, runs the models, plans one move per second and
  checks every step. The scanner shows a convex sector, which is resampled into the simulator's 75 × 100 mm
  window ([too small in both recorded runs, corrected
  since](docs/deployment.md#from-a-convex-sector-to-the-atlass-window)).
- WS1, the robot PC, runs `franka_ros2` and tracks each target pose at 1 kHz.

Each computer keeps its own ROS 2 domain (15 and 10). A Zenoh bridge connects them over a single TCP connection
and carries only the topics that they exchange. Wiring, calibration, the full topic list and troubleshooting are in
[`docs/deployment.md`](docs/deployment.md).

## Limitations

- The ultrasound is simulated from CT, with a rigid linear array and without deformation of the tissue.
- The target is the average position of L4 in the training patients. In a new patient, L4 can lie somewhere else,
  most of all to the side.
- The real robot was tested on one phantom, with one run per controller and with translation only.

## Getting started

These steps lead from the simulation to the real robot. Steps 3 and 5 need a CUDA GPU.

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

This runs all 83 test patients. With `--patients s0940 --episodes 1`, it runs a single episode. A run that was
interrupted continues from where it stopped.

#### 4 · Regenerate the tables and figures (CPU, minutes)

```bash
python scripts/report/comparison_table.py --out results/tables/comparison
python scripts/report/plot_results.py --out docs/assets/results
```

The scripts read the logs of the individual episodes in [`results/`](results), from which all numbers above were
computed, so they need neither a GPU nor step 3.

#### 5 · Train from scratch (optional)

```bash
huggingface-cli download jerryplain13/DeepUS-Nav-Transitions --repo-type dataset --local-dir data/out/main
python scripts/data/cache_latents.py --mode main --subjects train val test --encoder vjepa2_vitl --device cuda
python scripts/train/train_world_model.py --mode main --encoder vjepa2_vitl --recipe dino_wm --branches \
    --save checkpoints/world_models/vjepa2_dino_wm_main.pt
```

[`docs/reproduce.md`](docs/reproduce.md) explains how to build the data from TotalSegmentator and how to train the
other world models and the Representative Atlas.

#### 6 · Run on the robot

Activate FCI in Franka Desk first, and then use one terminal per line.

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

Calibrate the surface axes, the fan and the target before a run, as described in
[`docs/deployment.md`](docs/deployment.md) § 7. The console's STOP MOTION is not a replacement for the certified
emergency stop.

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

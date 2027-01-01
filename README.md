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

DeepUS-Nav controls a robot arm that moves an ultrasound probe over the back of a patient to a chosen vertebra, here the
fourth lumbar vertebra (**L4**). The robot has never seen this patient before. It has no CT scan of the patient and no
picture of the target, so it can only use the live ultrasound image and its own motion.

The project compares two ways to choose the next move. A **world model** predicts what the probe would see after a move and
looks for images that resemble L4. The **Representative Atlas**, the method of this project, estimates where on the spine
the probe is. It looks up similar images of other patients, for which the position on the spine is known.

- In simulation with 83 new patients, the probe ends at the right vertebra in 62.7 % of
  the episodes with the atlas and in 30.9 % with the world model.
- With the atlas, the probe also ends closer to L4 (37.5 mm away instead of 49.5 mm), and planning a step is 4.6 times faster.
- Both controllers also ran on a real robot without retraining, with a live scanner and a phantom of the lumbar spine. The atlas
  moved the probe from 70 mm before L4 to 23 mm beyond it, and the world model moved it away from L4. Stopping at L4 on real
  images is [still open](real_robot/runs/atlas/README.md).
- The dataset is public. It was simulated from the CT scans of 417 patients and contains 8.76 million moves with the images
  before and after each of them.

## Motivation

Finding one vertebra by ultrasound needs a trained operator, and a robot at the bedside has no scan of the patient to guide
it. To choose a good move, it has to predict what each possible move leads to.

One way is to predict the next image with a world model, as in [DINO-WM](https://github.com/gaoyuezhou/dino_wm) and
[V-JEPA 2-AC](https://github.com/facebookresearch/vjepa2), and to compare it with the goal. This works if the goal looks
different from its surroundings, but the vertebrae next to L4 look almost the same in ultrasound.

The other way is to predict the position of the probe. This can be learned from other patients if the exact position of every
image is known, which is the case for images that are simulated from CT scans. DeepUS-Nav builds both kinds of controller from
the same parts and compares them.

## Method

<p align="center"><img src="docs/assets/pipeline.png" width="100%" alt="Pipeline in two parts. a: simulated ultrasound images of 227 training patients pass through the frozen V-JEPA 2 encoder and the trained metric head, and the codes are stored with their positions along the spine as the Representative Atlas. b: one control step. The live image is encoded, and the planner draws 300 moves. The world model predicts the features after each move and compares them with images near L4. The atlas looks up the 32 nearest images, shifts their positions by the motion of the robot, and computes the expected distance to L4. The same planner uses either cost."></p>

<sub>The atlas is built once from the training patients (a). At every step, both controllers score the same moves, each with its own cost (b).</sub>

<details>
<summary>What each part of the figure shows</summary>
<br>

All images, positions and costs are recorded ones; the same colour always means the same place along the spine.

- **(a)** The atlas is built once from simulated ultrasound images of training patients (two of the 227 are shown). &Phi; maps the position *x* of every image to common coordinates *u*, in which all spines are straight and equally long. The metric head *g* is trained so that the distance between the codes of two images equals the distance between their positions in millimetres (*s* converts to millimetres). In the example both are 79. The codes are drawn along their two main directions.
- **(b)** Both controllers use the same encoder and the same planner (CEM), which draws 300 moves, keeps the best 30, and repeats this ten times. Only the cost of a move differs. The world model *f* predicts the features of the image after the move and compares them with 1,998 images taken near L4 in training patients; the cost is the mean distance to the five nearest. The atlas looks up the 32 images with the nearest codes. Their positions are guesses of where the probe is, weighted by *w* (similar images count more). They are shifted by the robot's own motion *A*&thinsp;&Delta;*x*, and the cost is their expected distance to the goal &mu;, the mean position of L4 in the training patients. In the two squares, dark dots are moves with a low cost, and the arrow is the chosen move. At this step, the world model prefers any long move, whereas the atlas prefers moves towards L4.

</details>

**Task.** At every step, the controller receives one ultrasound image. It moves the probe by at most 3 mm along each of the two
axes of the skin surface and turns it by at most 0.1 rad. The goal is the pose in which the image plane cuts L4. An episode has
80 steps and starts at a random position on the lower back.

### (a) Building the Representative Atlas

The atlas is built once and is the same for every new patient. It contains 90,800 simulated ultrasound images of 227 training
patients. For each image, it stores two things:

- **The position on the spine.** The positions of all patients are converted to common coordinates, in which every spine is
  straight and equally long. The same vertebra then has nearly the same coordinates in every patient.
- **A code of 32 numbers**, which describes the image. It is computed by the image encoder V-JEPA 2, which is used as published
  (*frozen*), and by a small network that we train, the *metric head*. The head is trained so that the codes of two images are
  as far apart as their positions, in millimetres.

The head is needed because the features of the encoder describe how an image looks, and images that look alike can come from
different vertebrae. If the position of a new image is estimated from the most similar stored images, the error is 37.6 mm with
the features alone and 27.4 mm with the codes. It would be 65.3 mm by chance.

### (b) One control step

Both controllers repeat the same four steps:

1. The encoder turns the live image into features.
2. The planner draws 300 possible moves, and the controller computes a cost for each of them.
3. The planner keeps the best 30 moves and draws new ones around them. After ten rounds of this *cross-entropy method* (CEM),
   it has settled on one move.
4. The robot makes this move, and the next image is taken.

They only differ in how they compute the cost of a move:

| | World model | Representative Atlas |
|---|---|---|
| Prediction | what the probe will see: the features of the next image | where the probe will be: 32 guesses of its position |
| Cost of a move | how much the predicted image differs from 1,998 training images taken near L4 | the expected distance of the guesses to L4 |
| Works if | L4 looks different from its neighbours | the guesses are close to the true position |

The atlas computes its cost as follows. The live image is turned into a code, and the 32 stored images with the nearest codes are
looked up. Their positions are 32 guesses of where the probe is. The robot can calculate how far each move would shift the probe,
so it shifts the guesses by the same amount and averages their distances to L4.

Suppose that half of the guesses lie at L3 and the other half at L5. Their average position is L4, so the probe would seem to
have arrived. The average of their distances to L4 is large, which shows that it has not. For this reason, the atlas keeps all
guesses instead of a single estimate.

In the animation at the top, both controllers start 68 mm away from L4. After 21 steps, the distance is 21.5 mm with the atlas and
56.2 mm with the world model.

<details>
<summary>Why each part of the atlas is needed</summary>
<br>

| Part | Why it is needed |
|---|---|
| V-JEPA 2 encoder | Two scans of the same position differ in almost every pixel, because the speckle, the brightness and the body are different. The encoder describes what is in the image instead. |
| 4 × 4 grid | The encoder returns features for 16 × 16 patches of the image. Averaging them to a 4 × 4 grid removes speckle and keeps where the bone surfaces are. |
| Metric head | It turns the similarity of two images into a distance along the spine. The error of the look-up falls from 37.6 to 27.4 mm. |
| Look-up of the nearest images (*k-NN retrieval*) | A network that predicts a single position would average L3 and L5 to a false L4, and it is 32.7 mm off. The look-up only returns positions at which training patients were scanned. |
| Images of 227 patients | With many patients, a similar anatomy can be found for a new one. |
| Motion of the robot (*odometry*) | The robot measures its own motion, so no network has to predict how a move shifts the guesses. |

<sub>The errors are median distances between the estimated and the true position, over 71,712 single images of the 83 test patients. For
this measurement, the look-up returned the weighted average of the positions of the 8 nearest images.</sub>

</details>

<details>
<summary>Which world model we compare with</summary>
<br>

We reimplemented two published world models, DINO-WM and V-JEPA 2-AC, each with two encoders (DINOv2 and V-JEPA 2). DINO-WM with
V-JEPA 2 was the best of the four on the validation patients, so it is the world model in all comparisons. There is no picture of L4
for a new patient, so the goal consists of 1,998 training images that were taken near L4 in other patients. The cost of a move is the
mean distance between the predicted image and the five most similar ones.

</details>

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

<p align="center"><img src="docs/assets/results.png" width="100%" alt="Results in four parts. a: maps of the true distance to L4, of the cost of the world model and of the cost of the Representative Atlas over the back of a test patient. b: median distance to L4 over 80 steps, which is lower with the Representative Atlas. c: the vertebra at which the probe ends in 249 episodes, more often L4 with the Representative Atlas. d: one run of each controller on a real Franka FR3; the atlas moves the probe from 70 mm before L4 to 23 mm beyond it, and the world model moves it away from L4."></p>

<sub>The costs of both controllers (a), the distance to L4 in simulation (b), the vertebra at which the probe ends (c), and one run each on the real robot (d).</sub>

<details>
<summary>What each part of the figure shows</summary>
<br>

- **(a)** The cost at every position on the back of one test patient (dark is low), with the paths of both controllers from the same start. The star is the goal. The cost of the atlas follows the true distance to L4 more closely.
- **(b)** Distance to L4 over the 80 steps. Lines are medians over the 83 test patients, and bands are interquartile ranges. The dotted line is a controller that knows the goal.
- **(c)** The vertebra at which the probe ends in 249 episodes. Every dot is one episode, drawn by its distance to L4 along the spine (horizontal, in vertebrae) and to the side (vertical).
- **(d)** One run of each controller on a Franka FR3 with a live scanner and a phantom of the lumbar spine, without retraining. The atlas moves the probe from 70 mm before L4 to 23 mm beyond it and does not stop at L4. The world model moves it away from L4.

</details>

### (a) Cost and true distance

A cost is useful for navigation if it becomes lower as the probe comes closer to L4. To test this, we computed the cost of both
controllers for the *true* image at each position, so errors in the prediction of the world model play no role. The maps show this
for one test patient. The rank correlation with the true distance (1 is perfect, 0 is none) is 0.36 for the world model and 0.66
for the atlas.

Three tests with more patients lead to the same conclusion, that the similarity of an image to L4 says little about where L4 is:

| Test | Result for the cost of the world model | Source |
|---|---|---|
| Agreement with the true distance to L4 (42 validation patients) | rank correlation of 0.26, compared with 0.65 for the atlas | [cost landscape](results/runs/val/cost_landscape.md) |
| Ranking of 8 moves at a distance of 10–30 mm from L4 | AUC of 0.509, which is chance level | [local ranking](results/runs/val/local_ranking.md) |
| Navigation with the patient's own L4 image as the goal | successful in 49.0 % of the episodes, compared with 71.1 % with images of other patients | [test table](results/tables/full_results.md) |

### (b, c) Navigation in simulation

Both controllers were tested on the 83 test patients, in three episodes per patient with the same starting positions. An episode is a
success if the probe stays within 30 mm of the goal for at least five steps in a row (**dwell@30**).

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

<details>
<summary>How the values are computed</summary>
<br>

↑ higher is better, ↓ lower is better. Success is the primary measure. Δ is the Representative Atlas minus the world model, with a 95 %
confidence interval from a bootstrap over the patients. The values are averages over the patients, except for the final distance
(average over the episodes, with Δ from the median of each patient) and the time (median). The second row only counts episodes that
start more than 30 mm away. All measures are defined in [`docs/architecture.md`](docs/architecture.md#metrics), where rows 2 to 4 are
called Reach30, Final error and At target level.

</details>

- Both controllers bring the probe into the region around L4, but they differ in where it ends. With the world model, it ends on the
  right vertebra about as often as with random moves (30.9 % and 28.1 %).
- Neither controller stays at its closest point. The median distance rises again after about 20 to 30 steps, with the world model
  almost to its value at the start.
- The atlas aims at the average position of L4. Its remaining error along the spine (14.2 mm) is about as large as the variation of L4
  between patients (15.2 mm, standard deviation), so it can hardly become smaller with this target. Neither controller corrects
  the error to the side.

### (d) Runs on the real robot

Both controllers also ran on a Franka FR3 over a phantom of the lumbar spine, with a live Siemens scanner and with the models unchanged
from the simulation. There was one run with each, so this is a demonstration and no statistical comparison.

| Position along the spine | Representative Atlas | World model |
|---|:---:|:---:|
| Start | 70.3 mm before L4 | 95.3 mm before L4 |
| End | **22.9 mm beyond L4** | 178.0 mm before L4 |

With the atlas, the probe moves along the spine towards L4 and passes it. With the world model, it moves away from L4. The atlas does not
stop at L4 yet, and its own estimate of the distance does not follow the probe ([what the log shows](real_robot/runs/atlas/README.md)).
Both controllers have only seen simulated images.

The settings differed from the simulation in two points. The atlas combined the guesses from the last three images. The world model
compared only eight possible moves, one step ahead, because its CEM plan takes more than 15 minutes on the robot's computer.

Videos of the arm and the live image side by side (10×): [Representative Atlas](docs/assets/real_atlas.mp4) ·
[world model](docs/assets/real_wm.mp4)

### Ablations

Each ablation changes one part of a controller. Most of them use the 42 validation patients, so the values differ from the main table.

- The atlas depends on its stored positions and on the robot's own motion. When the stored positions are shuffled between the images, L4
  is in the final image in 7.1 % of the episodes instead of 63.5 %. When the shifts that follow from the robot's motion are shuffled,
  dwell@30 falls from 73.8 to 42.1 %.
- The world model is limited by its cost, which only measures how similar an image is to L4. Another encoder, a plan of three moves instead of one, or the patient's own L4 image as the goal
  brought no clear improvement. When the model was also trained to predict the position of the probe, dwell@30 rose from 57.9 to 77.8 %
  with the same cost.
- Combining both controllers has advantages and disadvantages. If the world model takes over close to L4, dwell@30 rises from 78.3 to 85.1 %, but the probe ends farther
  away from L4 and less often on the right vertebra.

<details>
<summary>Table: parts of the Representative Atlas</summary>
<br>

The first group of rows changes a variant that combines the guesses from the last three images (a *three-frame belief*). The second group
changes the controller of the main results, which only uses the current image. The *motion map* translates a movement of the robot into a
shift on the spine. Validation patients, distances in mm, all other values in %.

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

</details>

<details>
<summary>Table: variants of the world model</summary>
<br>

The *horizon* is the number of planned moves, and a horizon of three is 6 times slower. In the control experiment, the position was
predicted as well but could not influence the rest of the model, and dwell@30 did not rise. The rows marked *test* use the 83 test patients,
and the others use the validation patients. Distances in mm, all other values in %.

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

</details>

<details>
<summary>Table: combination of both</summary>
<br>

Either the world model takes over as soon as the atlas estimates less than 20 mm to L4, or the costs of both are added. The first row uses a
single frame, and the other rows use three. Test patients, distances in mm, all other values in %.

| | dwell@30 ↑ | final distance ↓ | right vertebra ↑ | L4 in final image ↑ |
|---|:---:|:---:|:---:|:---:|
| **Representative Atlas** | 78.3 | 37.5 | **62.7** | 71.9 |
| until 20 mm, then the world model | 85.1 | 43.6 | 53.0 | 57.0 |
| until 20 mm, then stand still | 65.1 | **33.7** | 53.4 | **78.7** |
| costs of both added | **85.5** | 42.1 | 60.6 | 60.2 |

</details>

All tables, reference policies, sweeps and paired tests are in [`results/`](results). Each table is generated by a script from the logs of
the individual episodes.

## Real robot

<p align="center"><img src="docs/assets/system.png" width="100%" alt="Diagram of the system. WS2, a Jetson, captures the image of the Siemens scanner, encodes it, plans a move once a second and sends a target pose. WS1, the robot PC, tracks this pose at 1 kHz, moves the Franka FR3 and sends back the pose of the arm. The two computers are connected by Zenoh over one TCP link."/></p>

This section describes the setup, and [the results of the two runs](#d-runs-on-the-real-robot) are above. The work is divided
between two computers:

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

#### 4 · Regenerate the tables (CPU, minutes)

```bash
python scripts/report/comparison_table.py --out results/tables/comparison
python scripts/report/plot_results.py --out results/figures/distance_over_steps   # the curves of results (b)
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

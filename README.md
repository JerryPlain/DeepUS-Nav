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

<a href="docs/assets/hero.mp4"><img src="docs/assets/hero.gif" width="100%" alt="An FR3 scanning a CT patient's lumbar spine in simulation, L4 in gold; then the same model on the real FR3 over a lumbar phantom, beside the scanner's live B-mode"/></a>

<sub><b>Simulation:</b> a test patient the models never saw, built from its CT (lumbar spine inside the
skin, L4 in gold, the target plane outlined). After one turn around the scene, the representative atlas
steps from its start towards L4; beside it, the B-mode image it was given at each logged step and its
distance to the L4 plane, with the world model's from the same start. The simulator moves the probe
directly; the FR3 is drawn around it, placed by inverse kinematics at every logged probe pose.
<b>Real robot:</b> the same model on a Franka FR3 over a lumbar phantom (14&times; speed), with the
scanner's live B-mode and the distance to L4 along the spine from the run's log.
<a href="docs/assets/hero.mp4">Full video</a> &middot; <a href="docs/assets/trailer.mp4">both controllers side by side</a>
&middot; <code>scripts/report/render_card.py</code></sub>

**[Interactive demo](https://jerryplain.github.io/DeepUS-Nav/)** · **[🤗 Datasets](https://huggingface.co/collections/jerryplain13/deepus-nav-6b187a350eb69c71b14a4ee2)** ·
**[Trained weights](https://github.com/JerryPlain/DeepUS-Nav/releases/tag/weights-v1.0)**

If DeepUS-Nav is useful to you, please consider giving it a ⭐ — it helps others find it.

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

## How it works

Both controllers share a frozen **V-JEPA 2 ViT-L** encoder and a **CEM planner** (300
samples, 10 iterations, top 30) over a surface action $`a = (\Delta x, \Delta z, \Delta\alpha)`$
of at most 3 mm and 0.1 rad. Only the cost differs.

**World model.** A predictor $`f_\theta`$ imagines the next latent, $`\hat z_{t+1} = f_\theta(z_t, a)`$,
and the cost is the distance to an appearance goal: the 1,998 training frames taken within
15 mm of the population L4 target,
$`C_\mathrm{WM}(a) = \tfrac15 \sum_{g \in \mathrm{kNN}_5} \lVert \hat z_{t+1} - g \rVert`$.
Four predictors (DINOv2 or V-JEPA 2, times the DINO-WM or V-JEPA 2-AC recipe) were trained on
292 patients; V-JEPA 2 + DINO-WM was selected on validation.

**Representative atlas.** A metric head $`g_\phi`$ (16,384 → 512 → 512 → 32) is trained so that
embedding distance equals anatomical distance,
$`\big(\lVert g_\phi(x_i) - g_\phi(x_j) \rVert - \lVert (u_i - u_j) \odot s \rVert\big)^2 \to \min`$.
A new frame retrieves its 32 nearest atlas frames with canonical positions $`u_j`$ and weights
$`w_j`$; each candidate action moves them by the probe's own odometry $`A\,\Delta x(a)`$, and the
cost is the expected anatomical distance to the population target $`\mu`$:

```math
C_\mathrm{atlas}(a) = \sum_j w_j \,\big\lVert \big(u_j + A\,\Delta x(a) - \mu\big) \odot s \big\rVert
```

Neighbours split between L3 and L5 stay two hypotheses instead of averaging onto a false L4.
[`docs/architecture.md`](docs/architecture.md) gives the full design: the simulated task,
the canonical frame, both representations, the selection on validation and the ablations.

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

**How it was deployed.**

1. **Two computers on one switch.** WS1 runs Franka's ROS 2 stack at 1 kHz (FCI,
   `ros2_control`, state broadcasters); WS2 runs everything else. Their ROS 2 graphs (domains
   10 and 15) are joined by a Zenoh bridge.
2. **Real ultrasound in, simulated geometry out.** The scanner's live display is captured,
   cropped, and its convex sector resampled into the exact 75 × 100 mm linear-array window the
   models were trained on, so the encoder sees the geometry it knows.
3. **One guarded step at a time.** Each planned action becomes one Cartesian jog of at most
   4.5 mm, checked for pose and command freshness, step size, workspace and controller presence
   before WS1 executes it.
4. **Scored against a hand-marked target.** L4 is marked by holding the probe over it; every
   run is scored along the spine and laterally against that pose.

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
[`docs/deployment.md`](docs/deployment.md) is the complete record: wiring, network and ROS 2
domains, the bring-up of both computers with the expected output of every step, the ultrasound
path, calibration, a session from power-on to an autonomous run, scoring, and every failure met
on the way with its fix.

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

## Datasets

DeepUS-Nav builds its own data from public CT, and both datasets are open on Hugging Face
(CC BY 4.0), ready to download and use:

| Dataset | What it holds | Size |
|---|---|---|
| [🤗 **jerryplain13/DeepUS-Nav-Patients**](https://huggingface.co/datasets/jerryplain13/DeepUS-Nav-Patients) | 417 lumbar-spine patients from TotalSegmentator v2.0.1: CT at 1.5 mm, labels, the back surface, L1–L5 targets, the patient-level split (292 / 42 / 83) | 38 GB |
| [🤗 **jerryplain13/DeepUS-Nav-Transitions**](https://huggingface.co/datasets/jerryplain13/DeepUS-Nav-Transitions) | 8,757,000 simulated ultrasound transitions $`(I_t, a_t, I_{t+1})`$: random-walk rollouts and counterfactual 8-action fans, with probe states and true distances | 69 GB |

```bash
pip install -U "huggingface_hub[cli]"
huggingface-cli download jerryplain13/DeepUS-Nav-Patients    --repo-type dataset --local-dir data
huggingface-cli download jerryplain13/DeepUS-Nav-Transitions --repo-type dataset --local-dir data/out/main
```

<p align="center"><img src="docs/assets/dataset.png" width="100%" alt="A patient from CT, a rollout and a counterfactual fan"/></p>

[`docs/dataset.md`](docs/dataset.md) explains how they were built, step by step: the cohort
selection (1,228 CTs → 417 patients), the skin surface and the probe's state space, the
ultrasound renderer and its randomisation, the two kinds of transition, the QC every shard
passed, and how the latents, the world-model windows and the 90,800-frame representative
atlas are derived from them.

**Checkpoints.** The trained weights are a [release](https://github.com/JerryPlain/DeepUS-Nav/releases/tag/weights-v1.0):
the four world-model predictors, the representative atlas (metric head, 90,800-frame bank,
held-out check) and the appearance goal set, with checksums in [`checkpoints/`](checkpoints).
The frozen encoders, DINOv2 ViT-S/14 and V-JEPA 2 ViT-L, come from their own releases
(`scripts/data/fetch_encoders.py`).

## Reproduce

```bash
# the tables and figures, from the archived ledgers: minutes, no GPU
python scripts/report/comparison_table.py --out results/tables/comparison
python scripts/report/plot_results.py --out docs/assets/results

# a closed-loop run on the test patients
python scripts/experiments/run_closed_loop.py --protocol step1-test \
    --atlas-dir checkpoints/atlas --goal-feats checkpoints/atlas/goal_feats_15mm.npy \
    --checkpoint checkpoints/world_models/vjepa2_dino_wm_main.pt \
    --policies retrieval_single_cem atlas_goal_image --json results/eval/closed_loop/test.json
```

[`docs/reproduce.md`](docs/reproduce.md) walks through the full pipeline: patients, split,
rendered transitions, latents, the four world models and their selection, the representative
atlas, evaluation, and the videos.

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

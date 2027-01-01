# How DeepUS-Nav works

DeepUS-Nav steers an ultrasound probe to the transverse imaging plane through the **L4**
vertebra of a patient it has never seen. The controller gets only what a robot would have
at the bedside: the current B-mode frame and its own motion. It gets no CT of the patient,
no registration and no image of the target. Two representations are compared under that
constraint, on the same frozen encoder and the same planner:

- a **world model** predicts the latent of the next frame for each candidate action and
  moves toward views that look like L4 in other patients;
- the **representative atlas** places the current frame in a canonical spine coordinate
  frame, by retrieving training frames whose positions are known, and moves that position
  estimate toward the population L4 target.

<p align="center"><img src="assets/pipeline.png" width="100%" alt="Pipeline of both controllers: the atlas is built once from simulated images of training patients, and at every step both controllers score the same 300 moves with their own cost"/></p>

<sub>(a) The atlas is built once from the training patients. (b) One step of both controllers, with the formulas that this page explains. The [README](../README.md#method) describes every part of the figure.</sub>

## 1 · The simulated task

| | |
|---|---|
| Patients | 417 subjects of TotalSegmentator v2.0.1 with all five lumbar vertebrae reachable from the back, split 292 / 42 / 83 (train / val / test) at the patient level. Each CT is resampled to 1.5 mm. |
| Patient bundle | `ct.npy` (HU), `labels.npy`, `affine.npy`, the back surface as a height map, and a manifest with the target centroids (`scripts/data/prepare_patients.py`). |
| Probe | A linear array on the back. Its pose is a state $`(x, z, \alpha)`$ on the skin height map: two surface coordinates and an in-plane angle. The goal is the state whose transverse plane ($`\alpha = \pi`$) cuts L4. |
| Image | 150 × 200 pixels at 0.5 mm, i.e. 75 mm wide and 100 mm deep, rendered from the CT with SonoGym's model-based renderer (vendored in `src/deepusnav/us/_sonogym_conv.py`). |
| Action | $`a \in [-1, 1]^3`$, at most **3 mm** per surface axis and **0.1 rad** per step. |
| Episode | 80 actions from a random start on the patient's lumbar region; three episodes per patient, the same three starts for every controller. |

### Canonical spine coordinates

A probe position $`x`$ in a patient's CT is mapped to $`u = \Phi(x) \in \mathbb{R}^3`$ in the
`spine_cpr` frame: a body bounding-box frame whose cranio-caudal axis is replaced by the
patient's own L5 → L1 axis (L5 at 0.1, L1 at 0.9), with a quadratic through the L1–L5
centroids straightening the spine's curvature (a shear, so the inverse is analytic). The
same anatomical place gets nearly the same $`u`$ in every patient. The per-axis scale
$`s = (348, 251, 165)`$ mm per unit converts canonical distances back to millimetres.

### Metrics

| Metric | Better | Definition |
|---|:---:|---|
| **dwell@30** (primary) | ↑ | at least five consecutive states within 30 mm of the goal |
| Reach30 | ↑ | among episodes starting more than 30 mm away, the error ever reaches 30 mm |
| Final error / Final-5 | ↓ | error at the last state / median of the last five |
| At target level | ↑ | the probe ends over the goal vertebra: rounded cranio-caudal error divided by the patient's mean L1–L5 spacing is 0 |
| L4 in final image | ↑ | the L4 label is present in the last rendered frame |
| s / step | ↓ | wall time per step, rendering included |

Errors are planar distances on the skin in millimetres. The unit of analysis is the
patient; intervals are a patient cluster bootstrap (`scripts/report/metrics_def.py`).

## 2 · Shared by both: encoder and planner

**Encoder.** A frozen V-JEPA 2 ViT-L reads each frame letterboxed to 256 × 256 and returns
16 × 16 patch tokens of 1024 dimensions. Neither representation fine-tunes it.

**Planner.** Both controllers search the action with the cross-entropy method: 300 samples,
10 iterations, the 30 best refit a Gaussian, horizon 1, and the first action is executed.
Only the cost function differs.

## 3 · The world-model representation

The predictor $`f_\theta`$ imagines the encoder's tokens after an action:

```math
\hat z_{t+1} = f_\theta(z_{t-h+1:t},\ a_t)
```

It is a ViT over the patch tokens with a block-causal mask over frames; the action is
embedded by a $`1 \times 1`$ convolution and appended to every token. Two recipes are
reimplemented from their public code, each on two frozen encoders:

| Recipe | Depth | Heads | MLP | History | Loss | Learning rate |
|---|---|---|---|---|---|---|
| DINO-WM | 6 | 16 | 2048 | 4 frames | latent MSE, teacher-forced | 5e-4 |
| V-JEPA 2-AC | 24 | 16 | 4096 | 8 frames | L1 on layer-normed tokens + a two-step rollout term | 4.25e-4, 5 % warm-up |

All four predictors (DINOv2 ViT-S/14 or V-JEPA 2 ViT-L, times the two recipes) are trained
for 60 epochs × 5,000 windows on the 292 training patients, on rendered transitions and
counterfactual action fans. The model is **selected on val** by dwell@30:

| Encoder + recipe | val dwell@30 ↑ |
|---|---|
| **V-JEPA 2 + DINO-WM** | **0.579** |
| DINOv2 + DINO-WM | 0.365 |
| V-JEPA 2 + V-JEPA 2-AC | 0.294 |
| DINOv2 + V-JEPA 2-AC | 0.262 |

**Goal.** The patient's own L4 view is not available at the bedside, so the goal is an
**appearance prototype**: the 1,998 training frames whose probe position lies within 15 mm
of the population L4 target, from 170 training patients. The cost of an action is the mean
distance from the imagined latent to its $`k = 5`$ nearest goal exemplars, in the pooled
$`4 \times 4`$ token space:

```math
C_\text{WM}(a) = \frac{1}{5}\sum_{g \in \mathrm{kNN}_5(\hat z_{t+1})} \big\| \mathrm{pool}(\hat z_{t+1}) - g \big\|
```

How well does the predictor use its action? Given eight candidate actions from the same
state, the predicted latents identify the true successor 26.5 % of the time (chance
12.5 %). The world model reads the action, but weakly.

## 4 · The representative atlas

**Metric head.** The tokens are pooled to a $`4 \times 4`$ grid (16,384 dimensions) and mapped
by an MLP $`g_\phi`$: 16,384 → 512 → 512 → 32, with GELU. It is trained so that embedding
distance equals anatomical distance in millimetres, over all frame pairs in a batch:

```math
\mathcal{L} = \Big(\ \|g_\phi(x_i) - g_\phi(x_j)\| \;-\; \|(u_i - u_j) \odot s\|\ \Big)^2
```

(Adam, learning rate 1e-3, 4,000 steps of 256 frames.)

**The atlas.** 90,800 training frames from 227 patients, each stored as its 32-d embedding
together with the canonical coordinate $`u_j`$ of the probe that took it. Another 25 patients
of the training pool are held out to check the head; their median localisation error is
26.0 mm, and on the 83 test patients it is 27.4 mm (chance: 65.3 mm).

**Localisation.** A new frame is embedded and its $`k = 32`$ nearest atlas frames are
retrieved, with inverse-distance weights $`w_j \propto 1 / d_j`$. The result is not a single
coordinate but a set of hypotheses $`\{u_j, w_j\}`$: neighbours split between L3 and L5 are
kept apart instead of averaged onto a false L4.

**Motion.** A world displacement $`\Delta x`$ of the probe moves every hypothesis by
$`A\,\Delta x`$, where $`A`$ is the population mean of the world-to-canonical map (252 training
patients). The displacement of a candidate action comes from the robot's own surface model,
not from the image.

**Cost.** The expected anatomical distance to the population L4 target $`\mu`$ after the
action:

```math
C_\text{atlas}(a) = \sum_j w_j\ \big\| \big(u_j + A\,\Delta x(a) - \mu\big) \odot s \big\|
```

**Belief (optional).** The single-frame posterior can be folded over the last $`K`$ frames
with odometry, as in Markov localisation: each frame contributes a kernel likelihood
$`\ell_s(u) = \sum_j w_j \exp(-\|(u - u_j) \odot s\|^2 / 2h^2)`$ with $`h = 10`$ mm, and the
belief is their product along the motion. The headline controller uses $`K = 1`$; the real
robot used $`K = 3`$.

### Why each choice

- **A 4 × 4 grid of frozen tokens**: coarse enough to average speckle away, fine enough to keep
  where in the image the bright bone surfaces are.
- **A metric head instead of a position regressor**: a regressor unsure between L3 and L5 answers
  with their average, a confident and wrong L4; retrieval in a metric space can only answer with
  places training patients actually were.
- **Regressing the distance instead of a contrastive loss**: no temperature and no positive
  threshold to tune, and the embedding stays in millimetres. The scale $`s`$ is the population
  mean, so the target is one metric across patients.
- **32 hypotheses instead of one point**: neighbours split between L3 and L5 stay two hypotheses.
- **Motion from the robot, not the image**: the probe knows how it moves; nothing has to be
  imagined.
- **The goal pose, not the vertebra's centroid, as the target**: matching the centroid's surface
  position leaves L4 more than 3 mm out of the image plane in 84 % of patients; the solved pose
  makes L4 the most visible vertebra in 98.3 % of them (63.3 % otherwise).
- **The expected distance of all hypotheses, not the distance of their mean**: the mean of a
  belief split between L3 and L5 sits on L4.

Each is tested in the README's ablations.

## 5 · What the comparison shows

On 83 unseen patients the representative atlas ends closer (final error 37.5 vs 49.5 mm),
stops over the target vertebra twice as often (62.7 vs 30.9 %), keeps L4 in the final image
more often (71.9 vs 47.0 %) and plans in a fifth of the time (1.45 vs 6.72 s per step). The
30-mm reach rates are close (81.7 vs 75.3 %). The full table is in the
[README](../README.md#results) and [`results/tables/comparison.md`](../results/tables/comparison.md).

Neither controller corrects the **lateral** offset well: the population L4 target itself
varies by 19.7 mm (s.d.) across patients laterally against 15.2 mm cranio-caudally, and a
population prior cannot localise below that spread. The atlas's remaining cranio-caudal
error (14.2 mm) is at that floor; its lateral error (27.8 mm) is not.

### Ablations on val

| Variant | dwell@30 (%) ↑ |
|---|---|
| Representative atlas, three-frame belief | 73.8 |
| with the bank's coordinates shuffled | 58.7 |
| with the motion map shuffled | 42.1 |
| without odometry | 49.2 |
| with the world model as odometry | 55.6 |

Both the anatomical labels of the atlas and the probe's own motion carry the result.

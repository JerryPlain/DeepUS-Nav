# DINO-WM and V-JEPA 2-AC baseline study

Checked against the upstream publications and the official source repositories --
[DINO-WM](https://github.com/gaoyuezhou/dino_wm) and
[V-JEPA 2](https://github.com/facebookresearch/vjepa2) -- on 2026-08-21.

## Decision

Use SonoGym's model-based renderer (`sonogym_mb`, with CT refinement) as the bulk synthetic
data source. **Done since this note was written:** `deepusnav.envs.generate` now emits
contiguous rollouts alongside the branches and annotates every edge with
`edge_kind / edge_episode / edge_timestep / edge_group`, and `TransitionBatch.windows()`
cuts the temporal windows both methods need. `data/out/debug` has been regenerated in that
format; `data/out/full` is still empty.

Per-frame anatomy visibility (`frame_lumbar_fraction`, `frame_target_fraction`) and a
versioned renderer manifest have since been added too. **Per-frame canonical coordinates
are deliberately not stored:** they are exactly recoverable from `command` — every frame
is an endpoint of at least one edge — and the canonical frame itself is still being chosen
(`body_v0` / `spine_v1` / `curve_v2`), so storing a coordinate computed under a frame we
may replace would bake a stale derived value into millions of rows.

DINO-WM is the recommended first ultrasound baseline. Its frozen DINOv2-S/14 encoder and
~19M-parameter predictor are much cheaper to adapt, its 3D action interface is simple, and
its published history length of 3 fits this task. V-JEPA 2-AC remains an important second
baseline, but the released model uses a 1B-parameter ViT-g encoder plus an approximately
300M-parameter predictor and assumes a 7D absolute end-effector state. A full upstream
post-training reproduction uses 32 GPUs and about 62 hours of DROID video, so it should
start with released-checkpoint inference and a small training smoke test, not a full rerun.

## What the two baselines actually consume

| | DINO-WM | V-JEPA 2-AC |
|---|---|---|
| Visual input | RGB frames; frozen DINOv2 patch tokens | RGB frames; frozen V-JEPA 2 ViT-g feature map |
| Published resolution | 224 input; the publication reports 14x14 tokens from a 196px encoder view | 256x256, 16x16x1408 feature map |
| Temporal sample | `H+1`; usually H=3, frameskip=5 upstream | **8 frames** (released config) -- the publication says 16; see the V-JEPA 2-AC adapter |
| Conditioning | action, optional proprioception | 7D delta action and 7D absolute end-effector state |
| Loss | latent MSE with teacher forcing | latent L1 teacher forcing + two-step autoregressive rollout loss |
| Predictor | 6 layers, 16 heads, MLP 2048, ~19M parameters | 24 layers, 16 heads, hidden 1024, ~300M parameters |
| Planning | latent MSE to an image goal; CEM/MPC works best | latent L1 to image/subgoal; CEM/MPC |

Important source-level details:

- DINO-WM's action at time `t` is aligned with the edge from frame `t` to frame `t+1`.
  The official loader slices real trajectories and concatenates skipped actions when
  `frameskip > 1`.
- The published V-JEPA 2-AC recipe encodes each frame independently during action-conditioned
  post-training. The released code duplicates each static frame to fill a tubelet of 2.
- V-JEPA 2-AC interleaves `(action_t, state_t, visual_tokens_t)` and predicts the next
  visual feature map with block-causal attention.
- Both methods use a frozen visual target. A pixel decoder is optional and should not send
  reconstruction gradients into the dynamics predictor.

## Unified data contract

The persistent format should be a transition graph plus trajectory annotations. This
stores counterfactual branches without duplicating anchors and also exposes true contiguous
paths to both temporal models.

One patient per shard:

```text
images                         (M, 200, 150) uint8   native grayscale B-mode
frame_command                  (M, 3) float32        (i, k, alpha), truth only
frame_pose_world_from_probe    (M, 4, 4) float32     truth only
frame_probe_origin_canonical   (M, 3) float32        atlas/localisation label
frame_target_in_probe_mm       (M, 3) float32        supervision/evaluation only
frame_pos_error_mm             (M,) float32          evaluation only
frame_angle_error_rad          (M,) float32          evaluation only

edge_src                       (E,) int32             index into images/frame_*
edge_dst                       (E,) int32
edge_action_requested_cmd      (E, 3) float32         (di, dk, d-alpha)
edge_action_executed_cmd       (E, 3) float32         after clamp/body projection
edge_action_executed_mm_rad    (E, 3) float32         physical tangent mm, mm, rad
edge_kind                      (E,) uint8             rollout or counterfactual branch
edge_episode                   (E,) int32             contiguous episode id, -1 for branch
edge_timestep                  (E,) int32             order within episode, -1 for branch
edge_branch_group              (E,) int32             shared anchor id, -1 for rollout
```

Each shard also needs a versioned manifest containing patient/split, patient spacing,
target, renderer name and all renderer parameters, random seeds, image geometry, action
bounds, generator commit, and the list of fields permitted as model input.

Why this is preferable to making one universal video file:

- DINO-WM can read windows of 4 nodes / 3 edges from `edge_episode`.
- V-JEPA 2-AC can read windows of 16 nodes / 15 edges and compute its two losses.
- One-step ranking can read all edges in one `edge_branch_group`.
- Atlas labels and poses stay available without ever becoming policy inputs.
- Requested and executed actions are both preserved at boundaries, where clamping or
  snapping can make them differ.

`TransitionBatch` now implements most of this contract. `anchor_index` / `next_index` are
`edge_src` / `edge_dst`, `actions` is the requested action, and the four trajectory columns
are present. `executed_actions` is derived rather than stored — it is exactly
`next_command - command`, and a stored copy could only drift from the states it describes.

`frame_lumbar_fraction` / `frame_target_fraction` are measured from the label slice that
rendering already reslices, and `generation_manifest` records the provenance the arrays
cannot. `frame_canonical_u` is intentionally absent: it is derivable from `command`, and
the canonical frame is not frozen yet.

Shards written before the trajectory columns still load: `TransitionBatch.load` fills them
in as pure branch data. Do not throw those files away.

## Model adapters

Keep native data grayscale and non-square. Model-specific loaders should perform all
preprocessing:

### DINO-WM adapter

1. Repeat the ultrasound channel to RGB.
2. Aspect-preserving resize and letterbox to 224; avoid a center crop that removes part of
   the 200-pixel depth axis.
3. Use H=3 and frameskip=1 initially. A full SonoGym action already changes the image far
   above the measured speckle noise floor, so the upstream frameskip of 5 is unnecessary.
4. Normalize each action dimension using train-patient statistics only.
5. Disable ground-truth proprioception: use no token or a constant-zero token.

### V-JEPA 2-AC adapter

1. Repeat grayscale to RGB, letterbox to 256, and apply the released ImageNet
   normalization.
2. **Use the released 8-frame configuration as the primary setting** (decided
   2026-08-25), and treat the published recipe's 16 frames as a separately named ablation.
   The upstream publication and `configs/train/vitg16/droid-256px-8f.yaml` disagree -- 16 frames over 4 s against
   `dataset_fpcs: [8]` at `fps: 4` -- and only the config is a complete, runnable
   specification: it carries the patch size, tubelet, `auto_steps: 2`, predictor depth and
   the learning-rate schedule that the publication's one sentence does not. It is also what the
   released action-conditioned checkpoint was trained with, and it halves the cost of the
   more expensive of the two baselines. Label it "V-JEPA 2-AC (released 8-frame
   configuration)" and note that the upstream publication specifies 16.
3. Change both action and state projections from 7D to the ultrasound interface. Action is
   3D. For the image-only protocol, remove the absolute state token or replace it with a
   constant/predicted belief token; never feed the ground-truth probe command.
4. Keep the frozen encoder and train the predictor with L1 teacher forcing plus the
   two-step rollout term.
5. Disable horizontal flips and uncontrolled crops. A flip changes the sign/meaning of a
   spatial action unless actions, pose labels, and atlas coordinates are transformed too.

## Atlas integration

The architecture sketch should not use a pooled Atlas/CT vector. In the main experiment:

- The atlas is a **population prior built only from the 292 training patients**, not the
  held-out patient's CT.
- Build the occupancy atlas `A(c|u)` directly from training segmentation volumes.
- Build a model-specific latent atlas `Z_A[u]` by encoding training ultrasound frames and
  aggregating them by their canonical pose label.
- Retrieve `p(u|o_t)` by comparing the current latent to spatial prototypes. After the
  world model predicts `z_(t+1)` for a candidate action, retrieve again and score movement
  toward the target distribution.
- Store both the 3D canonical probe origin and the surface command/orientation now. The
  final belief grid may live in `(surface_u, surface_v, alpha)`, while the 3D occupancy
  atlas supplies anatomy probabilities. The current docs correctly identify this mapping
  as unresolved, so the data format must not prematurely discard either representation.

If ground-truth robot pose is supplied as a model input, localisation is largely solved and
the atlas contribution answers a different question. Report that as a separate
`US + odometry` protocol. A patient-specific preoperative CT is also a different,
registered-navigation setting and must not be mixed into the main unseen-patient claim.

## Data-generation sequence

1. Freeze this schema, the `US-only` observable-field policy, and the SonoGym MB+CT
   renderer manifest.
2. Add continuous random-walk rollouts with fixed episode appearance. Keep the existing
   K=8 branched sampler for counterfactual training/evaluation.
3. Build the train-only occupancy atlas now; it does not depend on ultrasound generation.
4. Run a debug set through both adapters and overfit a tiny batch. Verify exact action/frame
   alignment and two-step rollout.
5. Generate a pilot across many train patients, not many frames from a few patients. Plot
   performance against number of patients and transitions.
6. Only then launch the full generation. Generate train first; generate val/test once with
   frozen settings and never use them for renderer or schema choices.

## Why a shuffled-action control does not test action-conditioning

Recorded because the obvious design is wrong, cost a run to discover, and would have been
believed if it had happened to come out the other way.

The intent is sound: a predictor that ignores its action minimises latent MSE by copying
the last frame, which scores respectably and is worthless for ranking candidate actions.
The obvious test is to retrain against permuted actions and require the loss to get worse.
It does not. On the debug split, 16 windows, 300 epochs:

```text
honest actions      0.95368
shuffled actions    0.95625      <- indistinguishable
```

The reason is in the data, not the model. **In a rollout every visual history occurs
exactly once**, so the history alone already determines the next frame and the action is
redundant. A model that ignores it loses nothing, and the control matches the honest run
whether either has learned anything or not. The test is vacuous on rollout data, at any
scale -- more windows do not help, because each new window is again unique.

The branch fans are where the degeneracy breaks: one anchor, K actions, K different
successors, so only the action separates them. The gate is therefore **K-way action
matching** -- predict `z-hat_k` for each of the K actions from the same anchor, assign
each prediction to its nearest true successor, and compare against `1/K`. This is what the
counterfactual branches were generated for, and it is also the quantity the one-step
ranking metric is built on, so passing the gate and scoring the benchmark use one code
path (`deepusnav.models.world_model.k_way_action_matching`) rather than two that can
disagree.

## Branch edges are a training requirement, not only an evaluation set

Two predictors, identical in every respect except whether branch edges were in the
training set. Debug split, DINOv2-S/14 frozen, 200 epochs, K = 4:

| trained on | train | val (centred) | test (centred) | prediction spread |
|---|---|---|---|---|
| rollouts only | **25.2 %** (+0.1s) | 23.8 % (-0.4s) | 25.0 % (0.0s) | 17 % |
| rollouts + branches | **99.5 %** (+43.5s) | **43.1 %** (+5.3s) | **40.0 %** (+4.4s) | 42 % |

Rollout-only training scores at chance **on the data it was trained on**. That is not a
generalisation failure, it is a total one: the predictor never learned to read its action,
because in a rollout it never had to. Adding branch edges takes the same architecture to
99.5 % on training patients.

Why, in one number: a predictor that ignores its action must emit one vector for all K
targets, and the best single vector is their mean. On rollout windows that costs nothing,
because each history has exactly one target. On the debug branch fans it costs a residual
of **0.705** in latent MSE -- 4.9x the 0.144 that rollout-only training reaches, and it
cannot be optimised away. Branches do not encourage action-conditioning; they make
ignoring the action strictly more expensive than learning it.

Two consequences for the data budget. The counterfactual branches must be in the
**training** split, not held back for evaluation only -- so their 9:1 share of the `full`
preset's frames buys something for training as well as for scoring. And the fans used to
score must come from held-out patients, which the by-patient split already guarantees.

**Report the raw and the centred score together.** Raw nearest-neighbour assignment is
what a planner does; centring both sets first removes whatever the K predictions share and
isolates the part that varies with the action. On unseen patients they disagree sharply --
29.4 % raw against 43.1 % centred -- which says the action-dependent component transfers
while the absolute prediction is dominated by an unseen patient's appearance. Reporting
only one of them would hide that.

**The 99.5 % to 29.4 % collapse is the project's own question appearing at eight
patients.** It is a patient-count problem, not a data-recipe one, and it is the direct
argument for measuring performance against the number of training patients before
generating anything at full scale.

The overfit run has a second lesson attached: leave upstream's `dropout: 0.1` on and it
fights the memorisation being tested. Run that gate with dropout disabled; it is a test of
the code, not of the regulariser.

## Fair comparison before choosing the base

Use identical patient splits, native frames, actions, trajectory windows, Atlas-free
inputs, and evaluation candidate sets. Report compute and parameter count rather than
pretending the two models have equal scale.

Selection metrics, in order:

1. held-out-patient top-1 branch action accuracy, pairwise AUC, and regret;
2. 1/2/4/8-step canonical-position retrieval error under true action rollouts;
3. closed-loop success/final position and rotation error with the same CEM budget;
4. train-to-test patient generalization gap, wall-clock cost, and GPU memory.

Latent MSE/L1 is a diagnostic only, not the selection metric: a visually slow or collapsed
predictor can obtain a deceptively good latent loss while being useless for action ranking.

# `scripts/atlas/` — one entry point per way the atlas enters the system

A world-model planner has five places an atlas can be put: the **goal** it optimises
toward, a **prior** it fuses with what it sees, the **representation** it plans in, an
**index** it looks things up in, and the **input** its dynamics model is given. The files are named by which one, because that is the
taxonomy the comparison uses and the reason the methods fail differently.

| script | the atlas enters as … | needs at deployment | costs |
|---|---|---|---|
| [`as_goal_point.py`](as_goal_point.py) | **the goal** — distance to the population L4 target point | a fitted position head | nothing |
| [`as_goal_distribution.py`](as_goal_distribution.py) | **the goal** — the same target, under its across-subject covariance | the same head | nothing |
| [`as_level_prior.py`](as_level_prior.py) | **a prior** — level posterior = image evidence × atlas prior | the atlas grid **and a pose** | nothing |
| [`in_training_loss.py`](in_training_loss.py) | **the representation** — a coordinate loss on the predictor's output | a checkpoint trained with `--aux-coord` | **retrains the predictor** |
| [`as_predictor_input.py`](as_predictor_input.py) | **the input** — the coordinate goes into the predictor's proprio slot, so the dynamics know where they are | a checkpoint trained with `--input-coord`, plus the frozen head | **retrains the predictor** |
| [`as_retrieval_index.py`](as_retrieval_index.py) | **an index** — nearest neighbours in a metric latent space; position is a local weighted combination of indexed training frames' coordinates (k=1: exactly one training frame's), no parametric regression | a metric head and its bank (`train_metric_head.py`) | a metric head — a few minutes on one GPU |
| [`localise.py`](localise.py) | **Task 2b-R0**: not an integration but the gate under all of them — can one frame of an unseen patient be localised at all? Every read-out (`coord`, raw-encoder neighbours, the metric index at each k, an oracle neighbour, a shuffled bank) on identical queries and identical bank rows, with recall@10/20/30 mm, L1–L5 level accuracy, neighbour diversity and paired patient-level intervals | the metric index and the position head | nothing |
| [`localise_sequence.py`](localise_sequence.py) | **Task 2b-R1**: the belief over K consecutive rollout frames carried by the probe's own odometry (`deepusnav.atlas.belief`, Markov/Monte-Carlo localisation with retrieval as the sensor), against shuffled-motion, zero-motion, reversed, repeated-frame and embedding-mean controls on identical target frames | the metric index and a full-frame latent cache of the split | nothing |
| [`compare.py`](compare.py) | all of the above on one set of fans; `--list` prints the ladder with citations | — | — |

Row labels in tables stay short: `coord`, `maha`, `bayes/<pose>_<evidence>`,
`aux_coord/<checkpoint>`, `oracle_coord`. Earlier notes and logs call these M1a, M1b, M4,
M3 and Route B respectively; that numbering was an internal ladder and is retired.

## Where these five came from

Not from an enumeration — from the plan and from what the measurements ruled out, in order.

1. **`as_goal_point`** is the plan's own "minimal atlas" (`experiment_minimal.md` §1.2):
   keep the world model, change *only* the goal, from "looks like an L4 image" to "is near
   L4 in anatomical coordinates". The obvious first move, and ours.
2. **`as_goal_distribution`** is the step §1.2 says to take *after* the point target: use
   the population's spread, not only its mean. Ours.
3. **`as_level_prior`** came out of the `Pose_Atlas` branch. It is the classical
   probabilistic-atlas construction (IEEE TMI 1999) with the task framing
   of Pose-GuideNet (MICCAI 2024). It was kept because it never regresses a coordinate, so it
   was the one candidate that might not inherit the limit below.
4. **`as_retrieval_index`** is the plan's Track B, after AdLocUI (MICCAI 2022) and contrastive
   ultrasound retrieval with probe location (arXiv:2412.07741). Explored in `scripts/experiments/probe_retrieval.py` on the raw encoder
   (58–65 mm median, against 5.6 mm for the oracle neighbour); the metric head
   (`scripts/train/train_metric_head.py`) is what turned that into a read-out. It is the
   one read-out in the ladder that does not regress a coordinate, which is why `localise.py`
   pairs it against `coord` on identical frames: if retrieval localises where regression
   does not, the frozen-representation diagnosis was about the read-out, not the
   representation.
5. **`in_training_loss`** is what was left. R5–R8 fitted four different read-out heads on the
   *frozen* representation and every one landed between 0.53 and 0.55 AUC against the oracle
   coordinate's 0.892; R11 showed the level prior scores at or below chance even given the
   true pose. So the wall is not which head is bolted on — a single frozen frame does not
   carry position at the 9 mm scale a fan asks about. The only integration that attacks
   *that* is one that changes the representation, which means a loss the predictor is
   trained under. Precedent: "Learning to Navigate in Complex Environments" and
   "Reinforcement Learning with Unsupervised Auxiliary Tasks" (both ICLR 2017) for auxiliary
   spatial losses on a navigation representation; arXiv:2507.18424 (2025) for an auxiliary
   head on a V-JEPA predictor in ultrasound.

## What has *not* been tried, and why

These are variants and compositions of the five places above, not new places. Each is
listed with what it would need, because that is what decides whether it is worth a run.
(Atlas-as-input was on this list until it was built; the reason given for skipping it was a
prediction, and predictions are what the table exists to replace.)

| the atlas as … | what it is | precedent | why it is not here |
|---|---|---|---|
| **an action prior** | use the vector from the estimated pose to `μ_L4` to warm-start or bias the CEM sampling distribution | informed proposal distributions in CEM are standard | **not a new integration**: it consumes exactly the quantity `as_goal_point` computes, in a different part of the planner. Belongs in the closed-loop table as a planner variant of the `atlas` policy, not here |
| **a potential field** | replace distance-to-a-point with a value function `V(u)` over the canonical space (e.g. the task's own potential) | a generalisation of `as_goal_point` | for a single target it differs from the point cost only near the goal; deferred until the point cost is shown to work |
| **a hierarchy** | coarse: atlas level posterior chooses the vertebra; fine: image goal within the level | coarse-to-fine navigation | composes `as_level_prior` with the image goal, and both halves are at chance on their own |
| **an encoder objective** | fine-tune the *encoder* under the coordinate loss, not only the predictor | same family as `in_training_loss` | breaks the frozen-encoder premise both baselines share; the natural next step if `in_training_loss` helps but not enough |

The pattern is the point: everything that *consumes* a read-out pose — the input arm's
deployable row, the action prior, the level prior — inherits the same measured limit, and
only the arms that *change the representation* attack it. Whether that holds for the input
arm is now measured rather than asserted: its `@oracle_u` row says what context is worth,
its `@learned_u` row says what survives the localiser. That is why the list is short and why the one
training run in it was the last thing tried rather than the first.

## The one thing this layout is protecting

Every script calls the same scoring code (`deepusnav.atlas.scoring`): the same fan
sampling, the same position-only truth, the same patient-level cluster bootstrap. If each
file carried its own loop, a difference between two rows would stop being a difference
between integrations and start being a difference between two people's evaluation code.
The *definitions* live in the scripts, where a reader looks for them; the *measurement*
lives in one place. `compare.py` is the run that produces the reported table.

## What has to exist before any of these run

- a latent cache holding **each fan's anchor and its successors** — `cache_latents.py
  --frames fans`. A cache of random frames has, measured, one usable fan in twenty-one
  thousand.
- `results/atlas/target_spine_cpr.json` — the population L4 target, its covariance and
  `scale_mm_per_unit`, from `scripts/experiments/atlas_target.py`.
- `data/out/main/atlas/spine_cpr.npz` — the level occupancy grid, for `as_level_prior`
  only, from `scripts/experiments/build_atlas.py`.
- a fitted position head — `scripts/train/train_position_head.py` — for everything except
  `in_training_loss`, which brings its own.

Every one of those carries the subjects it was fitted on, and the scripts refuse to score a
subject that appears in any of them.

## Reading the output

**AUC is the load-bearing column, not Top-1.** `action_size` — prefer the largest action,
no image, no goal, no model — reaches 26.2 % Top-1 while scoring 0.489 AUC, *below* chance.
Any Top-1 here is read against that row, never against 12.5 %.

**`oracle_coord` is the ceiling**, at 0.892. It removes the read-out and leaves only the
target and the cost, so the gap between it and a learned row is what that row's read-out
costs — and closing that gap is what every method here is trying to do.

**For `aux_coord`, read the millimetres too.** Within one fan the anchor is shared, so a
head that read the action well and the anchor badly would still order the candidates. That
is the planner's own question and not cheating, but it is a different claim from "the
representation now carries position", so absolute localisation error in the query patient's
own millimetres is printed beside every `aux_coord` row. 34 mm is the spacing between
adjacent lumbar levels.

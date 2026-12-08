# Task 2b — Atlas integration, and where it fails

<!-- Generated from the JSON files in this directory. Do not edit by
     hand: re-running the experiment regenerates this file. -->

## What this task is

Task 2 asked whether the distance to an encoded **goal image** can order eight candidate
actions. It cannot: both encoders sit at 0.51–0.52 AUC, and replacing the predictor with
the true successor does not move that, so the limit is the cost. The goal image is also
rendered from the patient's own segmentation and does not exist for a new patient.

Task 2b rewrites the goal from *"the image looks like the target"* to *"the probe is near
the target anatomy"*, and asks the same question on the same fans with the same metric.
Three layers, and they answer different things:

1. **Is the geometry sound?** `oracle_coord` scores the atlas cost on *true* coordinates.
2. **Can the position be read off a frozen representation?** Five families of readout.
3. **Does putting the atlas into training help?** The `m3` / `control` / `wrong` arms.

## Summary table

**Table X. One-step action ranking under an anatomical goal, unseen val patients.**
Same counterfactual fans as Task 2: one anchor, $K=8$ candidate actions, every action's
true successor. Chance Top-1 is $1/K=12.5\%$, chance AUC is $0.500$. Every row is scored
on the same 3,990 fans over 42 patients; intervals are patient-level bootstrap
95 %. Arms differ from one another in exactly one thing, named in the row.

**Ceiling — `oracle_coord`, the atlas cost on true CT coordinates:** **0.8745 [0.8594, 0.8886]**, Top-1 71.5 [68.4, 74.5] % — on its own run of 7,980 fans over 42 patients, **not** the same fans as the rows below

| Encoder | Arm | Role | Top-1 (%) | **AUC** | Within-fan $r$ |
|---|---|---|---|---|---|
| **V-JEPA 2 ViT-L** | | | | | |
| | `m3` λ=0.3 — atlas in the loss | experimental arm | 22.9 [21.2, 24.7] | **0.5084 [0.5021, 0.5147]** | 0.0025 [-0.0051, 0.0107] |
| | `control` λ=0.3 — gradient cut | matched control | 25.5 [24.1, 26.9] | **0.5282 [0.5233, 0.5335]** | 0.0315 [0.0233, 0.0399] |
| | `wrong` λ=0.3 — atlas shuffled | is the gain anatomy? | 23.7 [22.0, 25.4] | **0.5204 [0.5147, 0.5266]** | 0.0242 [0.0155, 0.0334] |
| | `m3` λ=1.0 | experimental arm | *absent* | — | — |
| | `control` λ=1.0 — gradient cut | matched control | *absent* | — | — |
| | `vjepa2_dino_wm_main` — released baseline | no atlas | 21.1 [19.4, 22.7] | **0.4947 [0.4867, 0.5021]** | -0.0073 [-0.0178, 0.0030] |
| **DINOv2 ViT-S/14** | *not yet scored* | — | — | — | — |
| — | random | no information | 12.5 [11.6, 13.4] | **0.5014 [0.4969, 0.5052]** | 0.0038 [-0.0073, 0.0146] |
| — | action size | **no image, no goal, no model** | 16.5 [15.4, 17.6] | **0.4874 [0.4845, 0.4902]** | -0.0243 [-0.0326, -0.0155] |
| — | action size — inverted | **no image, no goal, no model** | 0.4 [0.2, 0.6] | **0.5126 [0.5098, 0.5155]** | 0.0243 [0.0155, 0.0326] |

## The gate

`experiment_version_3.md` §4.6: an atlas arm reaches Task 3 only if it **significantly
beats its own matched control on the same fans**. Lambda has to match — `m3_l0.3` against
`control_l1.0` is not a single-variable contrast, because λ=1.0 damages the predictor by
itself and the pairing then flatters the experimental arm.

- **V-JEPA 2 ViT-L / `m3_l0.3`: FAILS.** AUC 0.5084 [0.5021, 0.5147] is not separable from `random` (0.5014 [0.4969, 0.5052]) — the intervals overlap. Whatever it does against its control, it has not been shown to order actions better than chance, so the gate is not reached.

## What the three layers say together

`oracle_coord` shows the atlas coordinate frame, the L4 target and the geometric cost are
sound: given true position, the ordering is recoverable. Every arm that has to *estimate*
position from ultrasound lands near 0.5. The failure is therefore located in one step —
regressing absolute anatomical coordinates from an ultrasound image — and not in the
planner, the dynamics, or the atlas target.

§4.6 has a third clause for exactly this shape: *if every method remains near 0.5 AUC, the
atlas fusion has not solved fine-grained spatial identifiability, and method selection does
not proceed to `test`.*

## The sixth read-out: retrieval, and the localisation gate under it

Every read-out above regresses a coordinate. Retrieval does not — position is the indexed
training frames' own coordinates, found by nearest neighbour in a metric space — so it is
the one row that can separate *the representation carries no cross-patient position* from
*a coordinate is the wrong thing to read out of it*. It is measured twice: as a ranking
cost on the same fans, and as a localiser on those fans' frames (Task 2b-R0), where a
within-fan AUC cannot see the anchor's error and the millimetres can.

**V-JEPA 2 ViT-L.**
As a ranking cost on 7,980 fans over 42 patients: Top-1 17.8 [16.8, 18.7] %, **AUC 0.5423 [0.5365, 0.5475]**, within-fan $r$ 0.1192 [0.1034, 0.1332]; `random` 0.5019 [0.4989, 0.5048]. Absolute error of the coordinate it ranked with, on the successor frames: median 29.3 mm, mean 35.5, P90 67.5.
R3 — the same index queried with the **imagined** successor of `baseline/vjepa2_dino_wm_main`: AUC **0.5584 [0.5523, 0.5645]**, Top-1 25.2 [23.7, 26.5] %; localisation of the imagined frame against the real successor's position: median 31.8 mm, P90 66.7.
Localisation gate (R0), 71,820 frames of 42 patients against a bank of 90,800 frames from 227 patients: `metric/k8` median **29.3 [27.0, 31.9] mm** (`coord` 33.7 [31.6, 36.1], `oracle_nn` 1.4, `chance/k8` 64.4); recall@20 mm 28.2 [24.1, 32.1] %, level accuracy 58.2 [55.1, 61.1] %. Gate: median under adjacent level ✅, beats coord paired ✅, beats raw paired ✅, neighbours from more than one patient ✅, shuffled bank at chance ✅ → **PASSED**. Full table: `results/runs/val/task2b_atlas_integration/localisation/vjepa2_vitl__grid4x4.md`.
Multi-frame (R1), 37,600 rollout frames of 8 patients: `single/K1` 27.0 [23.7, 31.1] mm → `motion/K3` 24.6 [21.2, 28.6] → `motion/K5` 23.8 [20.4, 27.8]; of the K=3 gain -2.4 mm, kinematics -0.5 (share 21 %). Gate **PASSED**. Full table: `results/runs/val/task2b_atlas_integration/localisation/vjepa2_vitl__sequence.md`.
**DINOv2 ViT-S/14.**
As a ranking cost on 7,980 fans over 42 patients: Top-1 17.4 [16.6, 18.4] %, **AUC 0.5407 [0.5354, 0.5456]**, within-fan $r$ 0.1156 [0.1014, 0.1285]; `random` 0.4988 [0.4949, 0.5025]. Absolute error of the coordinate it ranked with, on the successor frames: median 29.4 mm, mean 35.3, P90 66.8.
R3 — the same index queried with the **imagined** successor of `baseline/dinov2_dino_wm_main`: AUC **0.5512 [0.5460, 0.5565]**, Top-1 26.3 [25.2, 27.4] %; localisation of the imagined frame against the real successor's position: median 31.8 mm, P90 65.8.
Localisation gate (R0), 71,820 frames of 42 patients against a bank of 90,800 frames from 227 patients: `metric/k8` median **29.4 [27.3, 31.9] mm** (`coord` 40.5 [38.3, 43.3], `oracle_nn` 1.4, `chance/k8` 64.4); recall@20 mm 27.8 [23.6, 31.7] %, level accuracy 57.9 [54.9, 60.8] %. Gate: median under adjacent level ✅, beats coord paired ✅, beats raw paired ✅, neighbours from more than one patient ✅, shuffled bank at chance ✅ → **PASSED**. Full table: `results/runs/val/task2b_atlas_integration/localisation/dinov2_vits14__grid4x4.md`.

- **V-JEPA 2 ViT-L: `m3_l1.0` is absent** from `vjepa2_vitl__dino_wm.json`, so any pairing that needs it is not reported.
- **V-JEPA 2 ViT-L: `control_l1.0` is absent** from `vjepa2_vitl__dino_wm.json`, so any pairing that needs it is not reported.
- **DINOv2 ViT-S/14 is missing.** `results/runs/val/task2b_atlas_integration/ranking/dinov2_vits14__dino_wm.json` does not exist. Produce it with `sbatch scripts/slurm/probe.sbatch rank_actions -- results/atlas_arms/dinov2_vits14__dino_wm/*.pt checkpoints/world_models/dinov2_dino_wm_main.pt --mode main --splits val --readouts l2 --json results/runs/val/task2b_atlas_integration/ranking/dinov2_vits14__dino_wm.json`.

## Source artifacts

- Ranking, per encoder group: `results/runs/val/task2b_atlas_integration/ranking/<encoder>__<recipe>.json`
- Frozen-representation probes and `oracle_coord`: `results/runs/val/task2b_atlas_integration/readout_probes/`
- Retrieval as a ranking cost: `results/runs/val/task2b_atlas_integration/readout_probes/<encoder>__retrieval.json`; the R0
  localisation gate: `results/runs/val/task2b_atlas_integration/localisation/` (`scripts/atlas/localise.py`)
- Action-conditioning health check per arm: `results/runs/val/task2b_atlas_integration/action_conditioning/`
- Implementation: `scripts/experiments/rank_actions.py`, `src/deepusnav/ranking.py`
- Arms trained by: `scripts/slurm/m3.sbatch`
- Generated from the JSON files in this directory (validation split).

# Task 3 — Closed-loop L4 navigation

<!-- Generated from the JSON files in this directory. Do not edit by
     hand: re-running the experiment regenerates this file. -->

## Standing caveat, before any number

**This loop was run before its gate passed.** `experiment_version_3.md` §4.6 stops the
ladder when every method sits near 0.5 AUC on Task 2b, and that clause had already fired.
These numbers are therefore **diagnostic**, not a method comparison: with no arm shown to
order single actions better than chance, a closed-loop difference cannot be attributed to
the method rather than to noise. They are archived because the diagnosis they support —
that the planner converges cleanly onto a wrong minimum — is itself the result.

## Rows struck through are void

**Every model-based row scored before 2026-09-10 planned on a near-black image.** The
environment returns frames as float in [0, 1]; the closed loop's encoder wrapper divided
them by 255 again, so the encoder saw a frame whose brightest pixel was 0.0006 and returned
the latent of a black image for every state. The "converges cleanly onto a wrong minimum"
diagnosis below describes that constant input, not the methods. `no_op`, `random`,
`oracle_geometry` and `atlas_oracle_coord` never touch the encoder and stand. The rows
return when the runs are repeated with the fixed encoder (`world_model_data.as_unit_interval`).

## Summary table

**Table X. Closed-loop navigation to L4, unseen val patients.** 20 patients ×
3 episodes = 60 episodes per policy, 60 steps each, every policy on the
same start states and the same episode seeds. Mean initial error is 47.1 mm for all rows.
`best` is the minimum position error over a trajectory; the two success tiers are
`protocol.FINE_MM` = 10 mm and `COARSE_MM` = 20 mm.

| Policy | best (mm) | succ@10 | succ@20 | hit@30 | SonoGym final (mm) | rot (°) |
|---|---:|---:|---:|---:|---:|---:|
| `oracle_geometry` — true pose, upper bound | — | 100.0% | 100.0% | — | 0.0 | 0.0 |
| **retrieval belief** K=3 + odometry — no world model | 20.5 | 25.0% | 50.0% | 86.7% | 42.5 | 59.3 |
| **retrieval belief + CEM** 300×10, H=1 — same cost, search instead of 8 candidates | 15.3 | 40.0% | 68.3% | 86.7% | 46.0 | 74.6 |
| retrieval single frame + CEM | 16.0 | 40.0% | 68.3% | 81.7% | 38.7 | 71.8 |
| retrieval belief with the **WM as odometry** + CEM | 25.9 | 23.3% | 45.0% | 63.3% | 40.1 | 44.7 |
| retrieval single frame K=1 | 21.2 | 25.0% | 53.3% | 73.3% | 40.9 | 42.5 |
| retrieval belief, **shuffled bank** | 32.1 | 13.3% | 26.7% | 46.7% | 78.9 | 28.1 |
| **ckpt + atlas retrieval**, H=1 — same ckpt and planner as `image_goal`, cost = index queried with the imagined frame | 28.0 | 15.0% | 35.0% | 55.0% | 44.1 | 56.7 |
| ckpt + atlas retrieval, greedy (8 candidates, no CEM) | 36.2 | 11.7% | 23.3% | 40.0% | 50.3 | 55.4 |
| atlas retrieval on the **true** successor frame, greedy — the R3 control (simulator renders the future; not a method) | 41.2 | 10.0% | 20.0% | 26.7% | 55.1 | 83.0 |
| ckpt + atlas retrieval aimed at **this patient's** L4 — same goal as `image_goal`, so the pair isolates the cost (not deployable) | 26.3 | 11.7% | 48.3% | 66.7% | 40.3 | 48.2 |
| **atlas as the WM's goal** — CEM H=1 toward a set of bank L4 views (no patient goal image) | 22.7 | 23.3% | 43.3% | 70.0% | 50.0 | 79.9 |
| atlas as the WM's goal, greedy | 34.6 | 11.7% | 18.3% | 43.3% | 55.4 | 18.7 |
| appearance goal on the **true** successor frame, greedy — control | 42.5 | 8.3% | 15.0% | 26.7% | 53.7 | 86.1 |
| **two-stage**: retrieval belief until 30 mm, then WM toward the bank's L4 views | 19.6 | 35.0% | 53.3% | 80.0% | 44.2 | 75.5 |
| retrieval belief with the **WM as odometry** (difference of retrieved positions) | 36.3 | 8.3% | 25.0% | 43.3% | 51.5 | 53.7 |
| ckpt + atlas retrieval, H=1 — **DINOv2** ckpt and index | 25.9 | 16.7% | 48.3% | 66.7% | 38.6 | 58.5 |
| ckpt + atlas retrieval, greedy — DINOv2 | 38.1 | 3.3% | 23.3% | 35.0% | 52.7 | 55.7 |
| atlas `m3` λ=0.3, H=1 | 27.2 | 13.3% | 35.0% | 60.0% | 48.5 | 88.4 |
| atlas `control` λ=0.3, H=1 — matched control | 26.4 | 21.7% | 31.7% | 60.0% | 43.9 | 79.2 |
| atlas `wrong` λ=0.3, H=1 — shuffled atlas | 44.8 | 3.3% | 6.7% | 20.0% | 53.6 | 67.2 |
| atlas `control` λ=1.0, H=1 | 22.1 | 31.7% | 48.3% | 68.3% | 43.3 | 62.0 |
| ~~atlas `m3` λ=0.3, H=5~~ **VOID — black input** | 32.8 | 1.7% | 18.3% | — | 93.2 | 0.7 |
| ~~atlas `control` λ=1.0, H=5~~ **VOID — black input** | 41.2 | 11.7% | 18.3% | — | 113.5 | 120.1 |
| `image_goal`, H=1 | 23.3 | 31.7% | 51.7% | 65.0% | 59.6 | 59.8 |
| ~~`image_goal`, H=2~~ **VOID — black input** | — | 8.3% | 15.0% | — | 60.7 | 21.7 |
| ~~`image_goal`, H=5~~ **VOID — black input** | 35.5 | 0.0% | 13.3% | — | 76.9 | 84.5 |
| `image_goal_greedy` — no planner | 34.0 | 18.3% | 31.7% | 48.3% | 68.0 | 12.6 |
| ~~`image_goal_greedy` — no planner (pre-fix run)~~ **VOID — black input** | — | 8.3% | 20.0% | — | 84.6 | 63.4 |
| `random` — **the control that means something** | — | 10.0% | 15.0% | — | 65.2 | 69.8 |
| `no_op` — not a control, see below | — | 0.0% | 5.0% | — | 47.1 | 77.2 |

**Read the columns in this order.** `best` and the success tiers say whether the policy
navigated. SonoGym's final error comes after them because on its own it rewards standing
still: `no_op` scores the mean initial error and reaches nothing.

**The rotation column is not a result.** The atlas cost is invariant in the probe's
rotation by construction — the canonical coordinate it uses is the probe *origin*, which
depends only on (x, z) — measured at 0.000e+00 mm across the full `NAV_RANGE`. The goal
angle π also sits on the upper edge of the reachable range, so any policy drifting upward
is clamped onto the target for free. The column is a property of the task.

## Significance

Fisher exact, two-sided, on the same 60 episodes.

| Comparison | succ@10 | succ@20 | hit@30 |
|---|---|---|---|
| retrieval belief vs `random` | 15/60 vs 6/60, p=0.053 ✗ | 30/60 vs 9/60, p=0.000 ✓ | — |
| retrieval belief vs its shuffled bank | 15/60 vs 8/60, p=0.163 ✗ | 30/60 vs 16/60, p=0.014 ✓ | 52/60 vs 28/60, p=0.000 ✓ |
| retrieval belief vs single frame | 15/60 vs 15/60, p=1.000 ✗ | 30/60 vs 32/60, p=0.855 ✗ | 52/60 vs 44/60, p=0.109 ✗ |
| ckpt + atlas retrieval vs `image_goal` H=1 (what the atlas adds to the world model) | 9/60 vs 19/60, p=0.051 ✗ | 21/60 vs 31/60, p=0.097 ✗ | 33/60 vs 39/60, p=0.352 ✗ |
| retrieval belief vs ckpt + atlas retrieval (what the world model adds to the atlas) | 15/60 vs 9/60, p=0.254 ✗ | 30/60 vs 21/60, p=0.139 ✗ | 52/60 vs 33/60, p=0.000 ✓ |
| retrieval on the true successor vs on the imagined one, both greedy (is it the imagination?) | 6/60 vs 7/60, p=1.000 ✗ | 12/60 vs 14/60, p=0.825 ✗ | 16/60 vs 24/60, p=0.175 ✗ |
| retrieval belief vs retrieval on the true successor (is it per-candidate retrieval?) | 15/60 vs 6/60, p=0.053 ✗ | 30/60 vs 12/60, p=0.001 ✓ | 52/60 vs 16/60, p=0.000 ✓ |
| retrieval cost vs image cost, **same patient-specific goal** (the single-variable pair) | 7/60 vs 19/60, p=0.014 ✓ | 29/60 vs 31/60, p=0.855 ✗ | 40/60 vs 39/60, p=1.000 ✗ |
| population target vs this patient's target, same retrieval cost (what the goal costs) | 9/60 vs 7/60, p=0.789 ✗ | 21/60 vs 29/60, p=0.195 ✗ | 33/60 vs 40/60, p=0.262 ✗ |
| atlas-goal WM vs `image_goal` H=1 (population L4 views vs this patient's goal image) | 14/60 vs 19/60, p=0.414 ✗ | 26/60 vs 31/60, p=0.465 ✗ | 42/60 vs 39/60, p=0.697 ✗ |
| two-stage vs retrieval belief alone (does the fine stage add anything?) | 21/60 vs 15/60, p=0.319 ✗ | 32/60 vs 30/60, p=0.855 ✗ | 48/60 vs 52/60, p=0.463 ✗ |
| WM-as-odometry belief vs the real odometry belief | 5/60 vs 15/60, p=0.026 ✓ | 15/60 vs 30/60, p=0.008 ✓ | 26/60 vs 52/60, p=0.000 ✓ |
| ckpt + atlas retrieval vs `random` | 9/60 vs 6/60, p=0.582 ✗ | 21/60 vs 9/60, p=0.019 ✓ | — |
| E3: retrieval belief CEM vs greedy (the search budget alone) | 24/60 vs 15/60, p=0.118 ✗ | 41/60 vs 30/60, p=0.063 ✗ | 52/60 vs 52/60, p=1.000 ✗ |
| retrieval belief CEM vs `image_goal` CEM (same planner, same budget) | 24/60 vs 19/60, p=0.447 ✗ | 41/60 vs 31/60, p=0.093 ✗ | 52/60 vs 39/60, p=0.010 ✓ |
| E2: WM as odometry vs real odometry, both CEM | 14/60 vs 24/60, p=0.077 ✗ | 27/60 vs 41/60, p=0.016 ✓ | 38/60 vs 52/60, p=0.006 ✓ |
| atlas H=1 vs `random` | 8/60 vs 6/60, p=0.777 ✗ | 21/60 vs 9/60, p=0.019 ✓ | — |
| atlas H=1 vs its paired control | 8/60 vs 13/60, p=0.337 ✗ | 21/60 vs 19/60, p=0.847 ✗ | 36/60 vs 36/60, p=1.000 ✗ |
| atlas H=1 vs its shuffled atlas | 8/60 vs 2/60, p=0.095 ✗ | 21/60 vs 4/60, p=0.000 ✓ | 36/60 vs 12/60, p=0.000 ✓ |
| `image_goal` H=1 vs `random` | 19/60 vs 6/60, p=0.006 ✓ | 31/60 vs 9/60, p=0.000 ✓ | — |
| retrieval belief vs atlas `m3` H=1 | 15/60 vs 8/60, p=0.163 ✗ | 30/60 vs 21/60, p=0.139 ✗ | 52/60 vs 36/60, p=0.002 ✓ |
| retrieval belief vs `image_goal` H=1 | 15/60 vs 19/60, p=0.544 ✗ | 30/60 vs 31/60, p=1.000 ✗ | 52/60 vs 39/60, p=0.010 ✓ |
| atlas H=5 vs `random` | 1/60 vs 6/60, p=0.114 ✗ | 11/60 vs 9/60, p=0.807 ✗ | — |
| atlas H=5 vs its paired control | 1/60 vs 7/60, p=0.061 ✗ | 11/60 vs 11/60, p=1.000 ✗ | — |  ⚠ **λ mismatch**: the arm is λ=0.3 and the control λ=1.0, which damages the predictor on its own, so this pairing is not single-variable.
| `random` vs `no_op` | 6/60 vs 0/60, p=0.027 ✓ | 9/60 vs 3/60, p=0.125 ✗ | — |

**`no_op` is not a valid control.** `best` is a minimum over the trajectory, so any policy
that moves beats one that does not, by construction — "26.4 mm beats 47.1 mm" is not
evidence. The control that carries meaning is `random`.

**What may be said:** at the 20 mm tier the atlas policy at H=1 beats a random walk.
**What may not:** that the gain comes from anatomy. Its paired control is not significant,
and that control is λ=1.0 against a λ=0.3 arm — not a single-variable contrast. The
λ-matched controls (`control_l0.3`, `wrong_l0.3`) exist now but have not been run in the
loop.

## The planner converges; it does not diverge

The probe command trace (`--dump-commands`, s0011, ep0, H=5) moves for 35 steps and then
holds `(x=113.77, z=110.42, α=π)` for 25, with x and z inside their bounds — not a wall.
CEM finds the cost's minimum and stops there, 82 mm from the true target.

This is why "add a termination criterion" cannot fix it: the cost is the only signal the
policy sees, and telling it to stop where the cost is lowest is what it already does. The
failure is in the cost surface, which §3–§4 of the diagnosis locate in the readout head.



## Source artifacts

- Aggregates and per-episode records: `results/runs/val/task3_closed_loop/`
- Implementation: `scripts/experiments/run_closed_loop.py`, `src/deepusnav/planner.py`
- Metrics: `src/deepusnav/envs/protocol.py`
- Run by: `scripts/slurm/closed_loop.sbatch`, merged by `scripts/slurm/closed_loop_merge.sh`
- Diagnosis: `docs/Experiments/experiment_version_3_diagnosis.md`
- Generated from the JSON files in this directory (validation split).

# Experiments

**One script, one question, one command.** Each entry below records what the script
answers, how to run it, and where its output goes -- which matters more than usual here,
because `results/eval/` is deliberately untracked on the argument that records are
reproducible from the scripts plus the commit. That is only true if the command is written
down somewhere that *is* tracked.

Paths assume the repository root and the environment from [`../slurm/_env.sh`](../slurm/_env.sh).
Anything marked **[GPU]** goes through `sbatch scripts/slurm/probe.sbatch <name> -- <args>`,
which resolves the script by name.

---

## The three tasks

Keeping these apart is what makes the rest readable. They are not the same question asked
at different scales.

| Task | Given → wanted | Metric | Chance |
|---|---|---|---|
| **① Action conditioning** | one anchor + K actions → assign each prediction to its true successor | assignment accuracy, `raw` and `centred`; **spread** = predicted spread / true spread | 1/K |
| **② One-step ranking** | one anchor + K candidate actions → order them by how close each gets to L4 | **pairwise AUC** (load-bearing), Top-1, regret, within-fan r; patient-level bootstrap CI | AUC 0.500 |
| **③ Closed-loop navigation** | a random start, ultrasound only → reach the L4 standard view in ≤ 60 steps | success@10/20 mm, final pose error, **improvement**, SPL | — |

① is a model health check, not a navigation task: a predictor that ignores its action emits
K identical predictions and scores at chance by construction. ② isolates the planner's
single decision. ③ is the navigation task itself.

**AUC is load-bearing, Top-1 is not.** One readout scored the highest Top-1 in the table
(21.2 %) with an AUC of 0.511 -- it picks the best candidate more often and cannot order the
rest.

---

## Task ① — does the world model use its action?

```bash
sbatch scripts/slurm/probe.sbatch score_action_matching -- \
    checkpoints/world_models/vjepa2_dino_wm_main.pt --mode main --splits val \
    --latents data/out/main/latents_fans/vjepa2_vitl --max-fans 8000 --device cuda \
    --json results/runs/task1_action_conditioning/vjepa2_dino_wm__val.json
```

Needs a cache holding each fan's **successors** (`--frames all` or `--frames fans`), not
just its anchors. Run this before anything downstream: a model at chance here makes every
cost measured on its predictions meaningless.

## Task ② — one-step action ranking

**Image-goal cost** (the interface both published baselines ship with). `--true-next` also
scores the readouts on the *true* successor latents, which removes the predictor and leaves
the cost alone.

```bash
sbatch scripts/slurm/probe.sbatch rank_actions -- \
    checkpoints/world_models/vjepa2_dino_wm_main.pt --mode main --splits test --true-next \
    --readouts l2 cosine centroid progress \
    --latents data/out/main/latents_fans/vjepa2_vitl \
    --max-fans 16000 --n-boot 1000 --device cuda \
    --json results/runs/task2_offline_ranking/vjepa2_dino_wm__test.json
```

**Coordinate cost** (the atlas side). Scores the oracle ladder in one run: true coordinate
against the patient's own goal, true coordinate against the population target, and the
learned coordinate against both.

```bash
python scripts/experiments/rank_position_cost.py \
    --head results/atlas/heads/vjepa2_vitl__grid4x4__n250.pt \
    --mode main --split train --dev-holdout \
    --latents data/out/main/latents_wm/vjepa2_vitl \
    --atlas-target results/atlas/target_spine_cpr.json \
    --max-fans 4000 --n-boot 1000 --json results/eval/stage1/ladder.json
```

## Task ③ — closed-loop navigation

```bash
sbatch scripts/slurm/probe.sbatch run_closed_loop -- \
    --policies no_op random oracle_geometry image_goal atlas atlas_oracle_coord \
    --split val --n-patients 42 --episodes 5 --steps 60 --device cuda \
    --checkpoint checkpoints/world_models/vjepa2_dino_wm_main.pt \
    --json results/runs/task3_closed_loop/vjepa2_dino_wm__val.json
```

Run the one-patient one-episode version first when anything upstream changed. A planner bug
does not raise -- it produces episodes, and the number comes out looking like a weak model.
That smoke run has already caught a failure that only appears on GPU.

---

## Supporting measurements

| Script | Question |
|---|---|
| `probe_position.py` | Can a learned head read canonical position out of a frozen latent, and how does that improve with training patients? Writes the head with `--save-head`. |
| `probe_temporal.py` | Does the localiser's error average down along a trajectory? Answers whether the residual is independent noise or a spatial field. |
| `probe_retrieval.py` | Does nearest-neighbour in raw latent space find the same anatomy on a new patient? (It does not -- 58–65 mm against 81 mm chance.) |
| `eval_cross_patient.py` | The same question for raw ultrasound appearance, without any encoder. |
| `atlas_target.py` | The population L4 target: mean, covariance, and the canonical-to-millimetre scale. **Training subjects only** -- it refuses a target estimated with a held-out subject. |
| `build_atlas.py` | `P(vertebra | canonical position)` over a grid, and what it can separate. Also the `spine_cpr` vs `body_box` ablation. |
| `analyse_target_alpha.py` | Where the fixed goal angle came from. |

## Where results go

`results/runs/` is **tracked**: those are the reported numbers and they should move
with the commit that produced them. `results/eval/` is not -- it holds exploratory runs,
and the contract is that any of them can be reproduced from the script plus the commit
recorded inside the file.

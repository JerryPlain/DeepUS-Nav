# Task 3A / 3B — coarse L4 acquisition with the retrieval belief

<!-- Generated from the JSON files in this directory. Do not edit by hand. -->

**Table X. Closed-loop acquisition of the L4 neighbourhood, unseen val patients.**
20 patients × 3 episodes = 60 episodes per policy, 60 steps, every
policy on the same start states and candidate seeds. *hit@30* is whether the position
error ever fell within 30 mm of L4 (the adjacent-vertebra scale, and the radius a
population target can be held to); interval is a patient-level bootstrap. *retention* is the
share of the 5 steps after first entry still inside; *occupancy* the share of the whole
episode inside; *final* whether the last step was. Rotation is not scored: the atlas cost is
α-blind by construction.

| Policy | hit@30 | best (mm) | improvement (mm) | steps to hit | hit@20 | hit@10 | final (mm) | retention | occupancy | final within |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **retrieval belief** (K=3, odometry) — the method | **86.7%** [78, 93] | 20.5 | +4.7 | 10 | 50.0% | 25.0% | 42.5 | 85% | 32% | 38% |
| retrieval belief, patient's own map — ceiling of the odometry model | **80.0%** [68, 92] | 21.1 | +4.2 | 9 | 48.3% | 21.7% | 42.9 | 86% | 34% | 42% |
| retrieval single frame (K=1) — is the history doing anything? | **73.3%** [62, 85] | 21.2 | +6.2 | 10 | 53.3% | 25.0% | 40.9 | 87% | 33% | 38% |
| retrieval belief, **shuffled bank** — is it anatomy? | **46.7%** [30, 62] | 32.1 | -31.8 | 4 | 26.7% | 13.3% | 78.9 | 71% | 13% | 5% |
| `random` — the control that means something | **26.7%** [20, 33] | 42.4 | -18.1 | 0 | 15.0% | 10.0% | 65.2 | 71% | 16% | 13% |
| `no_op` — the initial error, not a control | **15.0%** [8, 22] | 47.1 | +0.0 | 0 | 5.0% | 0.0% | 47.1 | 100% | 15% | 15% |

## Significance (hit@30, Fisher exact, two-sided, same episodes)

| Comparison | hits | p |
|---|---|---|
| `retrieval_belief` vs `random` | 52/60 vs 16/60 | p=0.000 ✓ |
| `retrieval_belief` vs `retrieval_single` | 52/60 vs 44/60 | p=0.109 ✗ |
| `retrieval_belief` vs `retrieval_belief_wrong` | 52/60 vs 28/60 | p=0.000 ✓ |
| `retrieval_belief_oracle_frame` vs `retrieval_belief` | 48/60 vs 52/60 | p=0.463 ✗ |

## How to read it

- **`retrieval_belief` vs `random`** says whether the belief navigates at all.
- **vs `retrieval_single`** says whether the history (R1) matters inside a loop, where the
  probe moves purposefully rather than at random — the test R1 could not run on rollouts.
- **vs `retrieval_belief_wrong`** says whether the gain is anatomy or merely "a direction to
  go": the shuffled bank keeps everything but the pairing of appearance with position.
- **`oracle_frame` vs `retrieval_belief`** bounds what a better odometry map could add.
- `retention` and `occupancy` are 3B: a policy that passes through the neighbourhood and
  leaves scores like `random` here whatever its hit rate.

Source: `results/runs/val/task3_closed_loop/task3a_retrieval.episodes.jsonl`.

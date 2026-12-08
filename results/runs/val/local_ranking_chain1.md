Local action ranking on **true rendered successors**, 42 val patients, states with true error in [20, 60] mm, 8 candidates each, each held for 1 step(s).

| quantity | mean | 95% CI | reads against |
|---|---:|---:|---|
| auc | +0.499 | [+0.485, +0.512] | chance 0.500 |
| auc_oracle | +0.514 | [+0.498, +0.531] | chance 0.500 |
| spearman | -0.003 | [-0.039, +0.033] | 0 |
| regret_mm | +2.772 | [+2.600, +2.947] | regret_random_mm below |
| regret_random_mm | +2.715 | [+2.652, +2.787] | an arbitrary pick |
| chosen_delta_mm | +0.096 | [-0.075, +0.269] | best_delta_mm below |
| best_delta_mm | -2.676 | [-2.727, -2.628] | the best candidate |

**Gate: FAIL** -- the population-set AUC's 95 % CI includes 0.5.

If the population arm is at chance and the oracle-image arm is not, the fine stage needs patient-specific appearance, which deployment does not have. If both are at chance, appearance cannot rank actions at this scale however the goal is chosen.

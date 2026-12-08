Local action ranking on **true rendered successors**, 42 val patients, states with true error in [10, 30] mm, 8 candidates each.

| quantity | mean | 95% CI | reads against |
|---|---:|---:|---|
| auc | +0.509 | [+0.496, +0.522] | chance 0.500 |
| auc_oracle | +0.533 | [+0.518, +0.547] | chance 0.500 |
| spearman | +0.018 | [-0.014, +0.051] | 0 |
| regret_mm | +2.685 | [+2.511, +2.841] | regret_random_mm below |
| regret_random_mm | +2.726 | [+2.651, +2.805] | an arbitrary pick |
| chosen_delta_mm | +0.025 | [-0.132, +0.165] | best_delta_mm below |
| best_delta_mm | -2.661 | [-2.724, -2.599] | the best candidate |

**Gate: FAIL** -- the population-set AUC's 95 % CI includes 0.5.

If the population arm is at chance and the oracle-image arm is not, the fine stage needs patient-specific appearance, which deployment does not have. If both are at chance, appearance cannot rank actions at this scale however the goal is chosen.

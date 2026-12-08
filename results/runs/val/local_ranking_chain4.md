Local action ranking on **true rendered successors**, 42 val patients, states with true error in [20, 60] mm, 8 candidates each, each held for 4 step(s).

| quantity | mean | 95% CI | reads against |
|---|---:|---:|---|
| auc | +0.520 | [+0.503, +0.536] | chance 0.500 |
| auc_oracle | +0.525 | [+0.508, +0.540] | chance 0.500 |
| spearman | +0.049 | [+0.004, +0.093] | 0 |
| regret_mm | +9.934 | [+9.192, +10.688] | regret_random_mm below |
| regret_random_mm | +10.739 | [+10.466, +11.045] | an arbitrary pick |
| chosen_delta_mm | -0.201 | [-0.850, +0.448] | best_delta_mm below |
| best_delta_mm | -10.135 | [-10.359, -9.916] | the best candidate |

**Gate: PASS** -- the population-set AUC's 95 % CI excludes 0.5.

If the population arm is at chance and the oracle-image arm is not, the fine stage needs patient-specific appearance, which deployment does not have. If both are at chance, appearance cannot rank actions at this scale however the goal is chosen.

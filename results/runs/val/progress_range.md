First entry below a threshold, then the change over the next 10 steps (negative = still closing), mm:

| row | <50 | <40 | <30 | <25 | <20 | <15 | <10 |
|---|---:|---:|---:|---:|---:|---:|---:|
| step2_g1_belief_cem__val:retrieval_belief_cem | -10.8(42) | -8.9(42) | -3.2(41) | -2.9(40) | +1.2(40) | +7.3(37) | +11.1(32) |

The same, but the best error reached within that window:

| row | <50 | <40 | <30 | <25 | <20 | <15 | <10 |
|---|---:|---:|---:|---:|---:|---:|---:|
| step2_g1_belief_cem__val:retrieval_belief_cem | -15.8(42) | -13.6(42) | -10.1(41) | -10.4(40) | -7.8(40) | -5.7(37) | -3.3(32) |

For contrast, the estimator that conditions on the current error instead -- it reports where a policy settles, not where it stops helping:

| row | 0-10 | 10-15 | 15-20 | 20-25 | 25-30 | 30-40 | 40-50 | 50-70 | 70-200 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| step2_g1_belief_cem__val:retrieval_belief_cem | +0.8(33) | +0.4(38) | +0.0(40) | -0.1(40) | -0.2(41) | -0.0(42) | -0.2(42) | -0.1(42) | -0.2(27) |

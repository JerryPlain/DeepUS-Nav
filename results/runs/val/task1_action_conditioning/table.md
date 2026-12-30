# Task 1 — Action-conditioning validity check

## Summary table

**Action-conditioning validity on unseen validation patients.** Each
counterfactual fan contains the same anchor state, $`K=8`$ candidate actions, and the
corresponding true successor for every action. Chance accuracy is $`1/K`$ = 12.5 %.
`Centered` removes the mean shared by the eight predictions and, separately, the mean
shared by the eight targets before nearest-successor matching. `Spread` is the mean
pairwise distance among predicted successors divided by that among true successors.

| Frozen visual encoder | Predictor recipe | Patients | Fans | Raw accuracy (%) | Centered accuracy (%) | Excess over chance (pp) | Pred./true spread (%) |
|---|---|---:|---:|---:|---:|---:|---:|
| V-JEPA 2 ViT-L | DINO-WM | 42 | 7,980 | 16.7 | **25.9** | +13.4 | 11.6 |
| DINOv2 ViT-S/14 | DINO-WM | 42 | 7,980 | 14.5 | **22.3** | +9.8 | 17.8 |
| Chance | — | — | — | 12.5 | 12.5 | 0.0 | — |

**Result.** Both predictors exceed the chance level of 12.5 % in centered matching,
showing that both use the commanded action on unseen patients. Their predicted successor
sets nevertheless span only 11.6 % and 17.8 % of the true successor variation,
respectively, indicating substantial underestimation of action-induced change. This is a
model-validity check rather than a navigation result; goal information and the Atlas are
not used.

## Method

We evaluated action conditioning using counterfactual branch fans from 42 held-out
validation patients. A fan consists of a common anchor state $`z_t`$, $`K=8`$ candidate
actions $`\{a_k\}_{k=1}^{K}`$, and their independently rendered true successors
$`\{z_{t+1}^k\}_{k=1}^{K}`$. For every candidate, the predictor produced

$$
\hat z_{t+1}^k=P(z_t,a_k).
$$

The patch-token grid was flattened and each prediction was assigned the index of its
nearest true successor in Euclidean latent distance:

$$
\hat \jmath_k=
\operatorname*{arg\,min}_{j\in\{1,\ldots,K\}}
\left\|\hat z_{t+1}^k-z_{t+1}^j\right\|_2.
$$

Raw matching accuracy was

$$
\operatorname{Acc}_{\mathrm{raw}}
=\frac{1}{K}\sum_{k=1}^{K}\mathbf 1[\hat\jmath_k=k].
$$

This nearest-successor decision is made independently for each prediction; it is not a
Hungarian one-to-one assignment. A predictor that ignores the action emits identical
predictions for all candidates and obtains an accuracy of $`1/K`$ = 12.5 % by construction.

Because absolute prediction error on an unseen patient's appearance can dominate the
smaller action-dependent displacement, we additionally report centered accuracy. Within
each fan, the prediction and target sets are centered separately,

$$
\tilde z_{t+1}^k=\hat z_{t+1}^k-
\frac{1}{K}\sum_i\hat z_{t+1}^i,
\qquad
\tilde z_{t+1}^{k,*}=z_{t+1}^k-
\frac{1}{K}\sum_i z_{t+1}^i,
$$

and the same nearest-successor accuracy is computed using the centered vectors. This
isolates the component that varies with the candidate action; raw accuracy remains closer
to how the uncorrected predictor behaves in downstream planning.

Finally, we quantify how strongly the predictor responds to actions using

$$
R_{\mathrm{spread}}=
\frac{\frac{2}{K(K-1)}\sum_{i<j}
\|\hat z_{t+1}^i-\hat z_{t+1}^j\|_2}
{\frac{2}{K(K-1)}\sum_{i<j}
\|z_{t+1}^i-z_{t+1}^j\|_2}.
$$

Fans were sampled evenly across patients: the evaluation cap of 8,000 gives
$\lfloor8000/42\rfloor=190$ fans per patient, for 7,980 fans and 63,840 candidate
assignments in total. The two models were evaluated on the same patient split and fan
prefixes. No goal image, anatomical label, coordinate, or Atlas quantity enters this
evaluation.


## Provenance

The **construction** — several actions applied to the same state, each one's true successor
recorded — follows *Overcoming Statistical Bias in Action-Controllable World Models*
([arXiv:2608.04653](https://arxiv.org/abs/2608.04653), 2026), whose Mini-SSMB
"applies multiple actions to the same state $s_t$ and records their corresponding next
states".

The **metric is ours**, and the reason is the action space. Theirs is three discrete choices
(left, right, forward), so their measures compare an action against its inverse (ARC<sub>inv</sub>)
and against a reference (ARC<sub>ref</sub>), and penalise motion under a zero action (Drift
Energy). With eight continuous candidates the question that has an answer is instead *which*
successor each prediction belongs to, so we report K-way identification. `Pred./true spread`
is the closest analogue to their Drift Energy, from the other side: theirs asks whether a
model moves when it should not, ours whether it moves enough when it should.

**Neither baseline evaluates this.** DINO-WM reports LPIPS, PSNR, SSIM, MSE and planning
success rate; none of those separates a predictor that uses its action from one that has
learned the conditional mean, which is exactly the failure this check exists to catch — and
did catch, on two of our own earlier checkpoints.

## Source artifacts

- V-JEPA 2 ViT-L + DINO-WM:
  `results/eval/stage1/b1_kway_full_vjepa.json`
- DINOv2 ViT-S/14 + DINO-WM:
  `results/eval/stage1/gate_kway_dinov2_val.json`
- Implementation:
  `src/deepusnav/models/world_model.py::k_way_action_matching`

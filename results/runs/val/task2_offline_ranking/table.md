# Task 2 — One-step action ranking

## Summary table

**Table X. One-step action ranking on unseen val patients.** Each counterfactual
fan holds one anchor state, $K=8$ candidate actions and the true successor of every action;
chance Top-1 is $1/K=12.5\%$ and chance AUC is $0.500$. A model ranks the candidates with
the cost it ships with, the latent distance from its predicted next state to an encoded
goal image. **TRUE $z_{t+1}$** replaces that prediction with the frame that actually
resulted, which removes the predictor and leaves the cost alone — it is the ceiling no
predictor can exceed. Truth is position error alone. Intervals are patient-level bootstrap 95 %
over 42 patients and 7,980 fans.

| Encoder | Readout | Next state | Top-1 (%) | **AUC** | Within-fan $r$ | Regret |
|---|---|---|---|---|---|---:|
| V-JEPA 2 ViT-L | L2 (published) | TRUE $z_{t+1}$ | 15.9 [15.1, 16.8] | **0.517 [0.512, 0.521]** | 0.051 [0.037, 0.064] | 4.218 |
| V-JEPA 2 ViT-L | L2 (published) | predicted | 29.8 [27.9, 31.8] | **0.516 [0.508, 0.524]** | 0.011 [-0.001, 0.022] | 4.017 |
| V-JEPA 2 ViT-L | cosine | TRUE $z_{t+1}$ | 15.3 [14.2, 16.2] | **0.514 [0.509, 0.518]** | 0.039 [0.027, 0.050] | 4.296 |
| V-JEPA 2 ViT-L | cosine | predicted | 29.4 [27.4, 31.4] | **0.515 [0.506, 0.524]** | 0.013 [-0.001, 0.026] | 4.036 |
| V-JEPA 2 ViT-L | centroid — control | TRUE $z_{t+1}$ | 5.8 [5.2, 6.3] | **0.503 [0.499, 0.507]** | 0.006 [-0.004, 0.016] | 4.541 |
| V-JEPA 2 ViT-L | centroid — control | predicted | 6.1 [5.6, 6.6] | **0.491 [0.487, 0.495]** | -0.028 [-0.036, -0.019] | 4.569 |
| V-JEPA 2 ViT-L | progress | TRUE $z_{t+1}$ | 21.5 [20.7, 22.4] | **0.504 [0.502, 0.507]** | 0.001 [-0.004, 0.007] | 4.336 |
| V-JEPA 2 ViT-L | progress | predicted | 30.0 [28.5, 31.6] | **0.508 [0.502, 0.513]** | -0.002 [-0.009, 0.006] | 4.084 |
| | | | | | | |
| DINOv2 ViT-S/14 | L2 (published) | TRUE $z_{t+1}$ | 15.4 [14.4, 16.3] | **0.508 [0.503, 0.512]** | 0.026 [0.014, 0.039] | 4.373 |
| DINOv2 ViT-S/14 | L2 (published) | predicted | 29.0 [27.9, 30.3] | **0.511 [0.506, 0.515]** | 0.010 [0.003, 0.016] | 4.082 |
| DINOv2 ViT-S/14 | cosine | TRUE $z_{t+1}$ | 15.8 [15.0, 16.5] | **0.508 [0.504, 0.513]** | 0.031 [0.019, 0.042] | 4.333 |
| DINOv2 ViT-S/14 | cosine | predicted | 28.9 [27.8, 30.1] | **0.513 [0.509, 0.518]** | 0.015 [0.008, 0.022] | 4.071 |
| DINOv2 ViT-S/14 | centroid — control | TRUE $z_{t+1}$ | 6.1 [5.6, 6.7] | **0.500 [0.497, 0.504]** | 0.000 [-0.010, 0.011] | 4.562 |
| DINOv2 ViT-S/14 | centroid — control | predicted | 6.8 [6.3, 7.4] | **0.491 [0.486, 0.496]** | -0.028 [-0.038, -0.018] | 4.569 |
| DINOv2 ViT-S/14 | progress | TRUE $z_{t+1}$ | 20.4 [19.4, 21.2] | **0.500 [0.497, 0.503]** | 0.004 [-0.004, 0.011] | 4.421 |
| DINOv2 ViT-S/14 | progress | predicted | 28.9 [27.7, 30.1] | **0.504 [0.501, 0.508]** | 0.003 [-0.003, 0.009] | 4.185 |
| | | | | | | |
| — | random | no information | 12.5 [11.8, 13.2] | **0.500 [0.497, 0.503]** | -0.002 [-0.010, 0.006] | 4.574 |
| — | action size | **no image, no goal, no model** | 26.2 [25.3, 27.2] | **0.489 [0.487, 0.492]** | -0.023 [-0.029, -0.017] | 4.772 |

**Result.** The published image-goal L2 cost sits between 0.51 and 0.52 AUC for both
encoders, and replacing the predictor with the true successor does not move it — so the
limit is the cost rather than prediction accuracy. Both numbers are an **oracle upper
bound** for this family: the goal image is rendered from the patient's own segmentation and
does not exist for a new patient.

**Top-1 must be read against `action size`, not against chance.** A rule that never looks
at an image — prefer the largest action — reaches well above chance Top-1 while scoring
*below* chance on AUC. The predictors' successor sets span only 12–18 % of the true spread
(Task 1), so the distance to a fixed goal depends mostly on how far a candidate sits from
the shrunken mean, which is monotone in the size of the action. AUC and within-fan
correlation are not reachable this way and are the load-bearing columns.

## Method

Fans are the counterfactual branches of the transition graph: one anchor, $K$ actions
applied from that same state, and the frame each produced. For every candidate the world
model predicts

$$
\hat z_{t+1}^k = P(z_t, a_k),
$$

and the baseline's planning cost is the latent distance to an encoded goal image
$z_{\mathrm{goal}}$,

$$
C(a_k) = \bigl\lVert \hat z_{t+1}^k - z_{\mathrm{goal}} \bigr\rVert_2 .
$$

The environment's own potential gives each action what it actually achieved,
$y_k = 0.03\,\mathrm{pos}_k + \mathrm{ang}_k$, and we report the position-only variant
beside it because a coordinate-based cost has no rotation term and mixing the two reads a
structural handicap as a difference between methods.

We report pairwise AUC as the primary metric,

$$
\mathrm{AUC} = \frac{\bigl|\{(i,j) : y_i < y_j \ \wedge \ C_i < C_j\}\bigr|}
{\bigl|\{(i,j) : y_i < y_j\}\bigr|},
$$

with pairs the environment does not separate dropped rather than counted as wins. Top-1,
regret and the within-fan Pearson correlation are reported alongside. Confidence intervals
resample **patients**, not fans: `main` offers two thousand fans per patient, so an interval
computed over fans measures how well a number is pinned down for one anatomy rather than
how it would move on the next patient.

Two controls are scored on the same fans as every cost. `random` establishes that the
scoring itself carries no leak. `action size` ranks by the magnitude of the candidate
action and uses no image, no goal and no model; it is included because Top-1 on this task is
reachable without any of them.

**What this bounds, and what it does not.** These numbers are *one-step*: a fan holds one
anchor, one action per candidate and that action's rendered successor, so a horizon longer
than one has no ground truth to be scored against and cannot be measured here. That is a
property of the data rather than a choice.

It matters because the closed loop plans over a horizon — five in DINO-WM's own
configuration — and scores only the final imagined frame. Two effects then pull in opposite
directions. Imagination is autoregressive and neither checkpoint was trained for it, so
error compounds; but candidates that have been rolled out five steps have also *separated*
five steps' worth, which can make them easier to tell apart. So the **TRUE $z_{t+1}$**
column is the ceiling for a one-step decision and not for the loop, and which effect wins is
the question the horizon sweep in task ③ answers. Reading this table as an upper bound on
closed-loop performance would be reading it past its evidence.

**Provenance.** The two ranking metrics follow the action-ranking evaluation of arXiv:2411.06559 (its Appendix D.2),
which scores a world model offline by how it orders actions *within one state*: their
*pair-wise accuracy* counts a (ground-truth, deviation) pair correct when the ground truth
scores at least as well, and their *state-level accuracy* requires it to beat every
deviation in that state — the quantities reported here as AUC and Top-1. The candidate set
differs, and in our favour: their deviations are elements chosen by a ranking model and
labelled by an LLM judge, so one annotated action is compared against unlabelled
alternatives, whereas a counterfactual fan renders every candidate's actual successor and
measures its actual cost. That is what makes a full ordering — and therefore regret, and an
AUC over all ordered pairs — available at all. The `action size` control is ours. Intervals
follow the cluster bootstrap of Field & Welsh, *JRSS-B* 69(3):369–390, 2007.


## Source artifacts

- V-JEPA 2 ViT-L: `results/runs/val/task2_offline_ranking/vjepa2_dino_wm.json`
- DINOv2 ViT-S/14: `results/runs/val/task2_offline_ranking/dinov2_dino_wm.json`
- Implementation: `scripts/experiments/rank_actions.py`, `src/deepusnav/ranking.py`
- Generated from the JSON files in this directory (validation split).

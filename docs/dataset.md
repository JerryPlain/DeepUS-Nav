# The datasets

DeepUS-Nav trains and evaluates on data it builds itself from public CT: 417 lumbar-spine
patients, and 8.76 million simulated ultrasound transitions rendered from them. Both are on
Hugging Face under CC BY 4.0, ready to download and use:

| Dataset | What it holds | Size |
|---|---|---|
| [**jerryplain13/DeepUS-Nav-Patients**](https://huggingface.co/datasets/jerryplain13/DeepUS-Nav-Patients) | 417 patients: CT, labels, skin surface, L1–L5 targets, the split | 38 GB |
| [**jerryplain13/DeepUS-Nav-Transitions**](https://huggingface.co/datasets/jerryplain13/DeepUS-Nav-Transitions) | 8,757,000 rendered (frame, action, frame) edges, one shard per patient | 69 GB |

```bash
pip install -U "huggingface_hub[cli]"
huggingface-cli download jerryplain13/DeepUS-Nav-Patients    --repo-type dataset --local-dir data
huggingface-cli download jerryplain13/DeepUS-Nav-Transitions --repo-type dataset --local-dir data/out/main
```

Both land where the code reads them (`data/patients`, `data/splits/full.json`,
`data/out/main/transitions/<split>/<pid>.npz`). `--include` fetches a subset, e.g.
`--include "transitions/val/*"` or `--include "patients/s0004/*"`.

<p align="center"><img src="assets/dataset.png" width="100%" alt="From CT to patients, transitions and training data"/></p>

## Why build it from CT

Learning and judging probe navigation needs three things real scanning cannot supply at scale:
the exact anatomical position of every frame, for hundreds of patients; action-conditioned
transitions $`(I_t, a_t, I_{t+1})`$, including what *several* actions would have shown from the
same state; and enough unseen patients to evaluate on. A CT supplies the anatomy, so every frame
rendered from it comes with its pose, its vertebra labels and its exact distance to the target,
and any number of probe motions can be tried from any state.

## 1 · Patients from CT

The patients come from [TotalSegmentator v2.0.1](https://zenodo.org/records/10047292): 1,228
CT scans with 117 segmented structures each. `scripts/data/prepare_patients.py` turns a case into
a bundle the simulator can render from:

1. resample the CT and the label maps to **1.5 mm isotropic**, keeping TotalSegmentator's ids;
2. segment the **body** from the CT and parameterise the **back surface** as a height map with
   outward normals, so a probe pose is a point on the skin plus an angle;
3. record each lumbar vertebra's label, centroid and volume, and run QC.

```
TotalSegmentator v2.0.1                         1,228 cases
  └─ resampled, body and skin surface, QC          672 accepted
       └─ all of L1–L5 present and reachable from the back
                                                    417 patients
```

| Rejected because | Cases |
|---|---|
| every target below the minimum volume | 384 |
| body truncated by the field of view | 112 |
| no target with a reachable skin surface | 60 |

Each bundle holds `ct.npy` (HU, int16), `labels.npy`, `affine.npy` (voxel → patient mm),
`heightmap.npz`, `surface.npz` and `manifest.json` (targets, volumes, QC). The arrays are
uncompressed so a whole population can be memory-mapped.

**Splits are by patient, never by frame**: 292 train, 42 validation, 83 test
(`splits/full.json`). Two frames of one patient share an anatomy, so a frame-level split
would leak the test anatomy. Everything population-level (the representative atlas, the L4
target, the motion map) is built from training patients only.

## 2 · Rendering ultrasound

A probe pose is a state $`(x, z, \alpha)`$ on the patient's height map: two surface
coordinates and an in-plane angle, the parameterisation of [SonoGym](https://github.com/SonoGym/SonoGym).
At that pose the CT and labels are resliced on a **linear array** of 150 lines × 200 samples at
0.5 mm (75 mm wide, 100 mm deep), and SonoGym's model-based renderer, vendored in
`src/deepusnav/us/_sonogym_conv.py`, turns the slice into a B-mode frame. Frequency, time-gain
compensation, point-spread function, noise level and gain are drawn at random once per episode and
then stay fixed, so that the images of one episode look like images of one scanner. Only the speckle
is new in every frame. The goal of every episode is the transverse plane ($`\alpha = \pi`$) that
cuts the patient's L4.

## 3 · Transitions

`scripts/data/generate_transitions.py` renders, for every patient, two kinds of edge
$`(I_t, a_t, I_{t+1})`$ into one shard:

| Edge kind | What it is | Per patient |
|---|---|---|
| **rollout** | contiguous random walks on the skin: 100 episodes of 50 steps | 5,000 |
| **branch** | counterfactual fans: 2,000 anchor states, 8 actions from each, every successor rendered | 16,000 |

Rollouts give the temporal windows a world model trains on (4 frames for DINO-WM, 8 for
V-JEPA 2-AC); branches give, for one state, the true outcome of several actions, which is what
action conditioning and one-step ranking are measured against. A shard stores the distinct
frames once (`images`, 200 × 150 uint8) and every edge as indices into them, with the action,
the probe state before and after, the true distance and angle to the target, and how much of
the lumbar spine and of L4 is in each frame. **Only `images` is a policy input**; everything
else is supervision or evaluation.

| Split | Patients | Transitions |
|---|---|---|
| train | 292 | 6,132,000 |
| validation | 42 | 882,000 |
| test | 83 | 1,743,000 |

Every shard passed QC before shipping (`scripts/data/qc_transitions.py`): whether the
image change an action causes stands out from the speckle floor, and how often a vertebra is
in the imaging plane at all. The 23 patients that raised a warning are listed on the dataset
card; results are worth reporting stratified by them.

## 4 · From transitions to training data

| What | Built by | From |
|---|---|---|
| encoder latents (DINOv2 ViT-S/14, V-JEPA 2 ViT-L, 16 × 16 tokens) | `scripts/data/cache_latents.py` | every frame of every shard |
| world-model training windows: 1.37 M rollout windows (DINO-WM, 4 frames; 1.26 M for V-JEPA 2-AC, 8 frames) and 4.67 M branch windows | `scripts/train/train_world_model.py` | the latents of the 292 training patients |
| canonical spine coordinates of every frame | `scripts/data/cache_coordinates.py` | the probe pose and the patient's spine |
| atlas features (V-JEPA 2 tokens pooled to 4 × 4, 16,384-d) | `scripts/train/train_position_head.py --extract` | the training latents |
| **the representative atlas**: 90,800 frames (400 per patient: 50 fans × 8 successors) from 227 patients, each with its canonical coordinate | `scripts/train/train_metric_head.py` | the features and coordinates; 25 further patients held out to check it |
| population L4 target and motion map | `scripts/experiments/atlas_target.py`, `run_closed_loop.py` | the 252 training patients of the development pool |

The trained results of this step are the [`weights-v1.0`](https://github.com/JerryPlain/DeepUS-Nav/releases/tag/weights-v1.0)
release; [`reproduce.md`](reproduce.md) has the commands in order.

## Regenerating instead of downloading

```bash
bash scripts/data/fetch_data.sh totalseg                       # TotalSegmentator v2.0.1, 23.6 GB
python scripts/data/prepare_patients.py --cases data_raw/totalsegmentator_v201 \
    --out data/patients --organ-set spine --workers 32
python scripts/data/make_jepa_split.py --patients data/patients --out data/splits
python scripts/data/generate_transitions.py --mode main --subjects train --shard 0/16   # ... 15/16, then val, test
python scripts/data/qc_transitions.py --mode main
```

Every shard records the commit, the renderer and its randomisation ranges, the task and the
sampling budget that produced it.

## Licence

Both datasets are derived from TotalSegmentator v2.0.1 ([publication](https://doi.org/10.1148/ryai.230024)),
released under CC BY 4.0, and keep that licence.

If you use them, please cite DeepUS-Nav (see the [README](../README.md#citation)) and
TotalSegmentator, and if they are useful to you, a ⭐ on the repository is much appreciated.

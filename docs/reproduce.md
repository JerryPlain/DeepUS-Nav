# Reproducing the results

Three levels, from cheapest to most expensive. The tables need only this repository; a
closed-loop run needs the patients and the weights; the full pipeline retrains everything.

## 1 · The tables and figures, from the ledgers (minutes, CPU)

Every reported number is recomputed from the per-episode ledgers in `results/`:

```bash
python scripts/report/comparison_table.py --out results/tables/comparison
python scripts/report/full_results.py     --out results/tables/full_results
python scripts/report/plot_results.py     --out docs/assets/results
python scripts/report/plot_real_robot.py  --out docs/assets/real_robot
python scripts/report/plot_atlas.py       --out docs/assets/atlas
python scripts/report/plot_system.py      --out docs/assets/system
```

The figures come in two styles. The plots of the README use `style/readme.py` and are set in Source
Serif 4, which lies in `style/fonts` with its licence. The overview figure and the figures of the
documentation use `style/style.py`.

## 2 · A closed-loop run (GPU)

Prepare the patients (section 3, steps 1-2), download the encoders and place the released
weights under `checkpoints/` (see [`checkpoints/`](../checkpoints)). Then, on the 83 test
patients with the protocol's constants:

```bash
COMMON="--atlas-dir checkpoints/atlas --checkpoint checkpoints/world_models/vjepa2_dino_wm_main.pt \
  --window 3 --neighbours 32 --h-mm 10 --goal-radius-mm 15 --goal-k 5 --candidates 8 --chunk 100"
python scripts/experiments/run_closed_loop.py --protocol step1-test $COMMON \
  --policies retrieval_single_cem atlas_goal_image --json results/eval/closed_loop/test.json
```

`--protocol step1-test` fixes 80 steps, three episodes per patient, horizon 1, 300 CEM
samples, 10 iterations, top 30 and seed 0; any flag given after it still wins. Each
finished episode is appended to `<json>.episodes.jsonl` before the next starts, so a
stopped job resumes where it was. `scripts/slurm/closed_loop.sbatch` shards the patients
over a Slurm array.

To record an episode frame by frame (pose, rendered B-mode, the controller's readout), as
the trailer does:

```bash
python scripts/report/record_episode.py --record-dir results/episodes --only s0940:1 -- \
  --protocol step1-test $COMMON --policies retrieval_single_cem atlas_goal_image \
  --patients s0940 --episodes 2
```

The recording also keeps the atlas's 32 hypotheses and their weights at every step.

The cost maps (the README's *Image similarity and distance to L4*) render a grid of probe positions over the
same patient's back and score each frame with both controllers' costs; every finished row is kept
in the cache, so a stopped run resumes (about 900 frames: minutes on a GPU, about an hour on CPU):

```bash
python scripts/report/plot_cost_maps.py --patient s0940 --device cuda \
    --cache results/analysis/cost_maps_s0940.npz --out docs/assets/cost_maps
```

## 3 · The full pipeline

### Environment

```bash
bash setup/setup.sh && source activate.sh
python setup/check.py
python scripts/data/fetch_encoders.py        # DINOv2 ViT-S/14 and V-JEPA 2 ViT-L
```

`setup/setup.sh` also clones the V-JEPA 2 source to `third_party/vjepa2`, which the encoder
loader imports. [`setup/README.md`](../setup/README.md) explains each piece of the runtime.

### 1 · Patients

The prepared patients and the rendered transitions are on Hugging Face; downloading them
replaces steps 1-3 ([`dataset.md`](dataset.md)):

```bash
huggingface-cli download jerryplain13/DeepUS-Nav-Patients    --repo-type dataset --local-dir data
huggingface-cli download jerryplain13/DeepUS-Nav-Transitions --repo-type dataset --local-dir data/out/main
```

To build them yourself instead:

```bash
bash scripts/data/fetch_data.sh totalseg     # TotalSegmentator v2.0.1 (CC BY 4.0), 23.6 GB
python scripts/data/prepare_patients.py --cases data_raw/totalsegmentator_v201 \
    --out data/patients --organ-set spine --workers 32
```

Each accepted subject becomes a bundle of CT, labels, affine, back-surface height map and
target centroids; `prepare_report.json` lists every subject and why any was rejected.

### 2 · Split

```bash
python scripts/data/make_jepa_split.py --patients data/patients --out data/splits
```

417 subjects, 292 / 42 / 83 at the patient level. Ultrasound is never stored; it is
rendered at run time.

### 3 · Transitions and latents (GPU)

```bash
python scripts/data/generate_transitions.py --mode main --subjects train --shard 0/16   # ... 15/16
python scripts/data/generate_transitions.py --mode main --subjects val
python scripts/data/cache_latents.py --mode main --subjects train val test --encoder vjepa2_vitl --device cuda
```

### 4 · World models (GPU)

```bash
python scripts/train/train_world_model.py --mode main --encoder vjepa2_vitl --recipe dino_wm \
    --branches --save checkpoints/world_models/vjepa2_dino_wm_main.pt
```

and likewise for `--encoder dinov2_vits14` and `--recipe vjepa2_ac`. Each checkpoint's
`.json` records the arguments it was trained with. Run the four on `val` with
`--protocol step1-val`, then:

```bash
python scripts/report/select_world_model.py results/runs/val/step1_frozen_wm
```

### 5 · The representative atlas (GPU)

```bash
python scripts/train/train_position_head.py --extract \
    --features results/atlas/features/vjepa2_vitl__grid4x4.npz \
    --latents data/out/main/latents_wm/vjepa2_vitl
python scripts/train/train_metric_head.py \
    --features results/atlas/features/vjepa2_vitl__grid4x4.npz \
    --out results/atlas/heads/vjepa2_vitl__grid4x4__metric.pt
python scripts/experiments/atlas_target.py --out results/atlas/target_spine_cpr.json
```

The metric head's file is the whole atlas at run time: the head, the 90,800 bank
embeddings and their canonical coordinates, and the held-out check. The population motion
map `population_frame.json` is computed by `run_closed_loop.py` on first use.
`checkpoints/atlas/` holds the three files under the names `--atlas-dir` expects.

### 6 · Evaluation

Section 2 above, on `val` first and then once on `test`.
[`scripts/experiments/README.md`](../scripts/experiments/README.md) lists the offline
experiments (action conditioning, one-step ranking, localisation) beside the question each
answers.

## The videos

The README's video needs MuJoCo Menagerie's FR3 model, which draws the arm in the simulation, and
the episodes recorded by `scripts/report/record_episode.py`:

```bash
git clone --depth 1 --filter=blob:none --sparse \
    https://github.com/google-deepmind/mujoco_menagerie third_party/mujoco_menagerie
git -C third_party/mujoco_menagerie sparse-checkout set franka_fr3

python scripts/report/render_card.py --episodes results/episodes --patient s0940 --episode 1 \
    --font SourceSerif4-Regular.ttf SourceSerif4-Semibold.ttf --frames-dir frames --out docs/assets/hero
```

The arm is display only: the simulator moves the probe, and `scripts/report/_fr3.py` places the
FR3 by inverse kinematics so that its probe sits at each logged pose (within 0.05 mm). The spine map
beside it needs the patient bundle in `data/patients`: it carries L1–L5 up to the skin and maps
them, and both probes' logged positions, into the canonical spine frame. The video
with both controllers side by side (`--sim-only` drops its real-robot ending, as the README's does):

```bash
python scripts/report/render_trailer.py --episodes results/episodes --patient s0940 --episode 1 \
    --real-atlas real_robot/runs/camera/real_deployment_atlas.mp4 \
    --real-wm real_robot/runs/camera/real_deployment_vjepa_dino.mp4 \
    --console-atlas <the atlas run's console recording>.mp4 \
    --console-wm <the world-model run's console recording>.mp4 \
    --font SourceSerif4-Regular.ttf SourceSerif4-Semibold.ttf --frames-dir frames --out docs/assets/trailer
```

Both need `pyvista` and an offscreen OpenGL (EGL or OSMesa). Both keep their frames in
`--frames-dir` and resume from them; `--shard K N` splits one render over N processes (run the
same command once more without `--shard` to encode). `render_trailer.py --scale 2` renders 4K.

# Cluster jobs

Four scripts, because there are four kinds of work. Every one takes the underlying
Python script's own flags after `--`, so a new experiment is a new command line rather
than a new file — the eleven job scripts these replace differed only in their arguments,
and the arguments belong with the run that used them, not in the repository.

| | what it runs | when |
|---|---|---|
| `generate.sbatch` | `generate_transitions.py`, 16-way array | once per split |
| `cache.sbatch` | `cache_latents.py` for one or more encoders | after generation, per encoder |
| `train.sbatch` | `train_world_model.py` | every predictor run |
| `probe.sbatch` | `probe_position.py` / `probe_retrieval.py` / `rank_actions.py` | evaluation |

## Caching latents for the full split

`main` is 417 patients of 23 100 frames. What that costs depends entirely on *which*
frames a consumer actually reads, so `cache_latents.py --frames` makes that a choice
rather than an accident:

| `--frames` | per patient | who reads it |
|---|---|---|
| `all` | 23 100 frames, 12.1 GB (V-JEPA) | `train_world_model.py` — windows span rollouts and both ends of every branch edge |
| `anchors` | 2 000 frames, 1.05 GB | `rank_actions.py` — it predicts each candidate's successor, so the true successors are never encoded |
| `random` | `--max-frames` of them | `probe_position.py`, which wants many patients and few frames each |

Caching every frame of every patient would be 5 TB; caching each split for what reads it
is under a tenth of that. The evaluation splits therefore get `anchors`, and only `train`
gets `all`. Point a consumer at a purpose-built tree with `--latents`, so the probe cache
under `latents/` is not overwritten by the world-model one under `latents_wm/`.

    # what rank_actions.py needs, both held-out splits
    ENCODERS=vjepa2_vitl SUBJECTS="val test" MODE=main sbatch scripts/slurm/cache.sbatch -- \
        --frames anchors --goals --out data/out/main/latents_wm/vjepa2_vitl

    # what the predictor trains on, 8 tasks over a strided slice of the patients
    ENCODERS=vjepa2_vitl SUBJECTS=train MODE=main sbatch --array=0-7 scripts/slurm/cache.sbatch -- \
        --frames all --patients 96 --out data/out/main/latents_wm/vjepa2_vitl

Caching **resumes**: a patient already on disk is skipped, each file is built under
`.part` and renamed only when complete, and the split manifest is rebuilt from whatever
the directory holds. A task that times out costs the one patient it was inside.

Three facts about the cluster the scripts were written for, which they encode so nobody
rediscovers them:

* **Compute nodes have no outbound network.** Encoder weights (`fetch_encoders.py`) and
  patient data must be downloaded from a login node first.
* **A bare `--` reaches the Python script.** `sbatch job.sbatch -- --flag` needs the `--`
  to stop *sbatch* claiming the flags, but Slurm forwards it, and argparse reads a lone
  `--` as "the rest is positional". Every wrapper drops a leading one; a job died
  with `unrecognized arguments: -- --goals` before they did.
* **There is no CPU-only partition**, so a GPU is allocated even for CPU work. Rendering
  is *faster on the CPU* — `render_view` is called per pose and nothing batches across
  poses, so the GPU pays a transfer per frame and idles between them. Measured on one
  patient: 20.2 s on an A40 against 6.7 s on the 16 cores that come with it.

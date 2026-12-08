# Setting up

```bash
git clone https://github.com/JerryPlain/DeepUS-Nav.git && cd DeepUS-Nav
bash setup/setup.sh                  # login node: needs the network
source activate.sh
python setup/check.py
pytest -q                          # ~325 tests, a few minutes on a CPU
```

`setup/setup.sh` is idempotent. Re-run it after pulling; it updates rather than rebuilds.

## What the runtime actually consists of

The environment is one of five pieces, which is why `conda env create` alone is not
enough:

| | what | where it comes from |
|---|---|---|
| 1 | third-party packages | `setup/environment.yml` |
| 2 | `deepusnav` itself | `pip install -e .` |
| 3 | V-JEPA 2 architecture | **source checkout** at `third_party/vjepa2`, on `PYTHONPATH` |
| 4 | encoder weights | `scripts/data/fetch_encoders.py` → `checkpoints/vjepa2/vitl.pt`, 5.1 GB |
| 5 | patients and transitions | generated separately; see `scripts/README.md` |

Piece 3 is the one that surprises people. `cache_latents.py` does
`sys.path.insert(0, "third_party/vjepa2")` and then imports
`src.models.vision_transformer` to build the architecture the released weights fit. There
is no PyPI package that does this, and the checkpoint will not load without it.

## Why the versions are pinned

`setup/environment.yml` pins exact versions rather than lower bounds. Two of them matter beyond
tidiness:

* **numpy 2.4.4.** `cache_latents.py` reads `.npy` headers through `np.lib.format`, whose
  private entry points differ between versions. A mismatch fails while reading a
  multi-terabyte cache, not at import.
* **timm 1.0.28.** V-JEPA 2's own dependency. Installing it into the same place as torch
  can pull a second torch in behind it; `setup/check.py` prints where each module was
  imported from for exactly this reason.

`setup/check.py` reports a version difference as a warning, not an error — a newer package
is not automatically wrong, but it is not the environment the reported numbers were
produced in either.

## Things about a shared Slurm cluster that will otherwise cost you a day

These held on the cluster the results were produced on; check which apply to yours.

* **Compute nodes have no outbound network.** Encoder weights, conda packages and patient
  data must all be fetched from a login node first. A job that tries to download hangs
  until its wall-clock limit.
* **There is no CPU-only partition.** A GPU is allocated even for CPU work. Rendering is
  genuinely *faster on the CPU* here — `render_view` is called per pose and nothing
  batches across poses, so the GPU pays a transfer per frame and idles between them.
  Measured on one patient: 20.2 s on an A40 against 6.7 s on its 16 cores.
* **Login nodes have no GPU.** Prepare and inspect there, compute in a job.
* **`XFORMERS_DISABLED=1` on a login node**, or DINOv2 routes attention through xFormers,
  which has no CPU kernel.
* **Home directories are usually too small.** The environment, the package cache and all
  data belong in a project workspace on a large filesystem; `setup/setup.sh` defaults to
  the workspace beside the repository.
* **The 5.1 GB encoder checkpoint is shared.** Point `checkpoints/` at the existing copy
  rather than downloading one each; see below.

## Sharing one copy of the weights and data

Nothing in the code writes to `checkpoints/` or `data/` during an experiment, so a team
can symlink one copy:

```bash
ln -s /shared/workspace/deepusnav/checkpoints checkpoints
ln -s /shared/workspace/deepusnav/data data
```

`checkpoints/encoders.json` records each file's sha256, and `cache_latents.py` writes that
hash into every cache manifest: a cache built from different weights is not a cache, it is
a silent change of experiment, so loading refuses to mix them.

## Running jobs

Job scripts live in `scripts/slurm/` and share `_env.sh`, which is the single place the
interpreter and `PYTHONPATH` are set. **After creating your own environment, either let
`scripts/slurm/_env.sh` find it beside the repository or set `DEEPUSNAV_PY` to its
interpreter.**

Each wrapper takes the underlying script's own flags after `--`:

```bash
sbatch scripts/slurm/train.sbatch -- --mode main --recipe dino_wm --branches
```

See `scripts/slurm/README.md` for what each job does and what caching the full split
costs.

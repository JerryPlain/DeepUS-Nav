# `scripts/`

Grouped by what a script is *for*, because the flat list had five different kinds of thing
in it and no way to tell which was which. Nothing here is dead code -- the renderer group,
for instance, is finished work whose numbers are already reported -- so the grouping
says "what stage is this" rather than "is this still alive".

| Directory | What lives there | When you run it |
|---|---|---|
| [`data/`](data) | Build the dataset: fetch, prepare patients, split, render transitions, encode latents, QC | Once, in the order listed in that directory's README |
| [`train/`](train) | The two things that are trained: the world model's predictor, and the localiser head | When a recipe or an objective changes |
| [`experiments/`](experiments) | **One script, one question.** Each produces one cell of `results/runs/` | Individually -- see [`experiments/README.md`](experiments/README.md) |
| [`renderer/`](renderer) | Renderer parity, benchmark and observation quality | Finished (Version 1); kept for reproduction |
| [`report/`](report) | Tables and figures, generated *from* result files rather than transcribed | After the experiments they read |
| [`release/`](release) | Staging and uploading the dataset to Hugging Face | On a release |
| [`slurm/`](slurm) | Job wrappers. `probe.sbatch` resolves a script by name, so `sbatch scripts/slurm/probe.sbatch rank_actions -- ...` keeps working wherever the file sits | |

## There is no "run everything" script

There used to be, and it was a mistake. A driver that chains eleven experiments hides which
one produced a number, makes a single failure abort the rest, and encourages running things
whose results nobody is about to read. Each experiment is one command, recorded in
[`experiments/README.md`](experiments/README.md) beside the question it answers.

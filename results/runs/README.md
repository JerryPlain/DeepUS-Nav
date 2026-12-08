# `results/runs/`

The outputs of the per-task experiments, split first by data split so no file has to be
asked which one it is.

```
results/runs/
├── val/
│   ├── task1_action_conditioning/   does the predictor's output change with the action?
│   ├── task2_offline_ranking/       does the world-model cost rank one-step actions correctly?
│   ├── task2b_atlas_integration/    localisation, readout probes and rankings of the atlas
│   ├── task3_closed_loop/           closed-loop development runs
│   ├── step1_frozen_wm/             the four frozen world models, compared on val
│   └── active_disambiguation/       a gated probe: can a deliberate move resolve the belief?
└── test/
    ├── step1_frozen_wm/             the selected world model on test
    └── task2b_atlas_integration/    offline localisation on test
```

Each directory holds the JSON a script wrote and a `table.md` generated from it; the
script that produced a file is named in the file's first line. The commands are listed
beside the question each one answers in [`scripts/experiments/README.md`](../../scripts/experiments/README.md).

## What was fixed before the test run

Everything about how the tasks are measured was fixed on `val`; `test` was run once with
those choices. A re-run was allowed for an infrastructure failure (memory, a time limit, a
path) or a correctness bug, and never to change a cost, a checkpoint, a threshold, a seed,
or which patients and controllers are reported.

## Sources of the protocol

| Element | Source |
|---|---|
| Action-conditioning construction (several actions from the same state, each with its true successor) | [arXiv:2608.04653](https://arxiv.org/abs/2608.04653) |
| One-step ranking metrics (pairwise AUC, Top-1) | [arXiv:2411.06559](https://arxiv.org/abs/2411.06559), Appendix D.2 |
| MPC around CEM and its constants | the DINO-WM ([arXiv:2411.04983](https://arxiv.org/abs/2411.04983)) and V-JEPA 2-AC ([arXiv:2506.09985](https://arxiv.org/abs/2506.09985)) planners |
| Final position and rotation error, the task and the renderer | SonoGym ([arXiv:2507.01152](https://arxiv.org/abs/2507.01152)) |
| SPL | [arXiv:1807.06757](https://arxiv.org/abs/1807.06757) |
| K-way successor identification, `spread`, the counterfactual candidate fan, dwell and the per-axis metrics | this repository |

The rotation column carries a caveat inherited from the task: the goal angle is π and the
reachable range ends at π, so a policy drifting upward is clamped onto the target for free.

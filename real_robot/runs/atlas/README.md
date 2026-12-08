# Closed-loop run to L4 — population atlas

`20260921_1759__atlas__cem__step4.5mm_int1.0s__run01`, 2026-09-21, FR3 + convex probe on a lumbar phantom.

Route: **population atlas** — V-JEPA2 ViT-L encoder, `grid4x4` pooling, the 90,800-row
retrieval bank, a three-frame motion-aligned belief, and the one-step CEM planner. No
world model in the loop.

## Result

| | in the plane | along the spine |
|---|---|---|
| initial error | 92.8 mm | 70.3 mm |
| **best** | 84.9 mm | **1.2 mm** |
| final | 88.0 mm | 22.9 mm |
| succ@10 | no | **yes** |
| hit@30 | no | yes |

60 steps, 191 mm of commanded travel, 100 s.
Stopped on the step budget, not on arrival: the reference runs every episode to timeout
(`USNavEnv.terminate_on_success` is False) because `retention@30mm` is defined on the
steps *after* the first entry.

The two columns differ because this rig's atlas localises **along** the spine and not
**across** it: a purely lateral 47 mm hand jog moved the belief's lateral estimate
−11 mm (it should have moved +48) and its cranio-caudal estimate −61 mm (it should not
have moved at all). The run therefore starts on whatever lateral offset the operator set
by hand -- here 61 mm -- and keeps it; `max_lateral_excursion_mm` holds the lateral
component once the probe is 25 mm off the line it was armed on, which is the straight
stretch in the figure.

## Files

| file | what |
|---|---|
| `20260921_1759__atlas__cem__step4.5mm_int1.0s__run01.csv` | per tick: belief cost, proposal, robot pose, true error |
| `20260921_1759__atlas__cem__step4.5mm_int1.0s__run01.json` | the configuration in effect, the planted target, and the drift from the reference's settings |
| `20260921_1759__atlas__cem__step4.5mm_int1.0s__run01__trajectory.png/.pdf` | the figure |

## Settings, against the reference

Belief `window` 3, `k` 32, `h_mm` 10; CEM 300 samples, 10 steps, top-30, seed 0 — all
the reference's own defaults. Drift recorded for this run:

- none

Standing deviations of the rig, which no yaml setting can close:

- rotation is planned but never commanded: the loop publishes a translation and the jog adapter moves a position, while the reference environment applies d_alpha
- depth is never commanded (surface_depth_per_step_mm = 0): the reference re-reads the height map so the probe follows the skin, here the motion is a slide in the calibrated plane
- the run stops on budgets, on a jog the adapter rejects, and on a sustained rise in the cost -- real-rig safety stops with no analogue in the simulated episode
- the rig's probe is a curved array and the atlas was fitted on SonoGym's linear array; with rectify_fan in effect the scanner's sector is resampled into the atlas's 75 x 100 mm window before encoding (see 'rectification' for the numbers), otherwise the raw sector is fed

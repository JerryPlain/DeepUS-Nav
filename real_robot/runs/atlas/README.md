# Closed-loop run to L4 — population atlas

`20260921_1759__atlas__cem__step4.5mm_int1.0s__run01`, 2026-09-21, FR3 + convex probe on a lumbar phantom.

Route: **population atlas** — V-JEPA2 ViT-L encoder, `grid4x4` pooling, the 90,800-row
retrieval bank, a three-frame motion-aligned belief, and the one-step CEM planner. No
world model in the loop.

## Result

| | in the plane | along the spine |
|---|---|---|
| start | 92.8 mm | 70.3 mm before L4 |
| closest | 84.9 mm | 1.2 mm, while passing L4 |
| **end** | 88.0 mm | **22.9 mm beyond L4** |
| succ@10 | no | yes, while passing |
| hit@30 | no | yes |

60 steps, 191 mm of commanded travel, 100 s.
Stopped on the step budget, not on arrival: the reference runs every episode to timeout
(`USNavEnv.terminate_on_success` is False) because `retention@30mm` is defined on the
steps *after* the first entry.

The run starts on whatever lateral offset the operator set by hand -- here 61 mm -- and keeps
it; `max_lateral_excursion_mm` holds the lateral component once the probe is 25 mm off the line
it was armed on, which is the straight stretch in the figure.

## It passed L4 but did not stop there

The probe crossed the level of L4 after 57 s without stopping and spent the last 27 s swinging
between 20 and 29 mm beyond it. Nothing in the csv says that the atlas knew where L4 was:

- **Its own estimate does not follow the probe.** `cost_mm` is the expected distance to L4 that the
  loop minimises. Its correlation with the true distance is 0.11 in the plane (95 % interval −0.22
  to 0.41) and 0.06 along the spine (−0.24 to 0.39); block bootstrap, 10 ticks a block.
- **It went on after L4.** Before the crossing 47 of 57 plans (`prop_y`) point toward L4, after it 13
  of 43.
- **Where it ended, the plan changes direction from one picture to the next.** One run cannot tell
  whether that place is L4 seen with an offset or a chance turning point.

The recorded pictures, put through the same code again, give the estimate along the spine itself:
41, 48 and 18 mm before L4 in the three thirds of the run (medians), while the probe was really 61
and 10 mm before and 26 mm beyond.

Two things make this run harder than the simulated ones, besides the step from simulated to real
images. The probe was 61 to 85 mm to the side of L4, and moving sideways misleads the belief: in a
purely lateral 47 mm hand jog its lateral estimate moved −11 mm (it should have moved +48) and its
cranio-caudal estimate −61 mm (it should not have moved at all), while in two hand sweeps along the
spine it followed about 40 % of the movement (`../../rus_wm/tools/README.md`). And the window cut
out of the live picture was too small (`docs/deployment.md`, section 6); with the right window the
replayed estimate still stays near 47 mm before L4 from start to end.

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
- those numbers were wrong on the day: the window was 62 x 83 mm and began 14 mm below the face (`docs/deployment.md`, section 6)

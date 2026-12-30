# Closed-loop run to L4 — DINO-WM world model over V-JEPA2

`20260921_1856__vjepa__wm-greedy-atlas_appearance__step4.5mm_int1.0s__run01`, 2026-09-21, FR3 + convex probe on a lumbar phantom. Same rig, same phantom, same
planted target and same surface calibration as the atlas run in `../atlas`, one hour
apart. The model is the only thing that differs.

Route: **DINO-WM world model** — `vjepa2_dino_wm_main.pt`, the DINO-WM recipe (4 frames,
256 patches, MSE, `normalize_reps` off) over a frozen V-JEPA2 ViT-L encoder. Goal: the
deployable appearance goal (`atlas_goal_image`), 1,998 bank frames within 15 mm of the
population L4 from 170 training patients, nearest k = 5. Planner: the one-step
`LookAheadPolicy` — 8 candidates drawn once from seed 0, one of them the no-op. No atlas, no
retrieval belief, in the loop.

The planner is the **one-step greedy variant**, not the CEM planner of the simulated
results. CEM is MPC around a 5-step horizon; on this Jetson a single CEM plan (300 samples x horizon 5
x 10 optimisation rounds) ran past 15 minutes without finishing, and a 60-step run needs
twelve of them. The run's json records that departure.

## Result

| | in the plane | along the spine |
|---|---|---|
| initial error | 112.3 mm | 95.3 mm |
| best | 112.3 mm | 95.3 mm |
| final | **190.6 mm** | **178.0 mm** |
| succ@10 | no | no |
| hit@30 | no | no |

47 steps, 156 mm of commanded travel, 78 s. **The best point of the run is its first
one**: it never got closer to L4 than where it started, and ended 78 mm further away.

Stopped by the follow-through guard, not by a budget: the last three jogs moved about 20%
of what they asked for. The TCP was 0.78 m from the base, near the FR3's 0.855 m reach,
where an outward step is almost entirely projected away. So the distances above are
compressed — the probe was commanded further than it went. The **direction** is not
affected by that, and the direction is the finding.

## Why it went the wrong way

It never proposed going the right way. Over 47 steps it chose 2 of its 8 fixed candidates
and every proposal had a positive spine component, while the atlas on the same
calibration proposed spine components spanning -3.0 to +3.0 mm, moved toward L4 and passed it.

`tools/wm_probe.py` imagines one step from a real frame and sweeps one axis at a time.
Along the spine the goal cost is a **U**, not a slope: 99.9 at -1.0, 127.6 standing still,
98.6 at +1.0. It rewards how far an action moves, not where it goes, and the 1.3 that
separates the two ends on a range of 32 is the whole reason the probe went one way rather
than the other. With the seed-0 candidate set, 5 of whose 7 real moves have a positive
spine component, that tiebreak landed the same way every tick.

Two more numbers from the same frame. Sweeping **rotation** — which this rig never
commands — gives the widest range of the three axes, 41. And the frame itself costs 147
while every imagined frame costs 96 to 128: passing it through the predictor with a zero
action already moves it 20 closer to the goal set than the encoder put it, so the ranking
happens where the goal set was never calibrated.

The run's own csv makes the point without the world model in the way. `cost_latent` is
the goal cost of the **real** frame, and over 78 ticks it correlates with the true
distance to L4 at **r = -0.69**: further away scored better. One caveat on that number —
the probe stayed between 112 mm and 191 mm out and never came near L4, so it measures the
cost far away and says nothing about whether there is a basin at L4 itself.

Both routes stand on the same simulated training data and see the same real pictures, and
neither stops at L4 on them: the atlas run passes it, and its estimate does not follow the probe
either (`../atlas/README.md`). What is particular to this route is the shape of its cost. A U
along the spine rewards moving far, whichever way.

## Files

| file | what |
|---|---|
| `20260921_1856__vjepa__wm-greedy-atlas_appearance__step4.5mm_int1.0s__run01.csv` | per tick: goal cost of the real frame, proposal, robot pose, true error |
| `20260921_1856__vjepa__wm-greedy-atlas_appearance__step4.5mm_int1.0s__run01.json` | the configuration in effect, the planted target, and the drift from the reference's settings |
| `.png` / `.pdf` | the figure |

## The figure

Three panels. Left, the path in the skin plane, ink darkening with the step. Middle, the
truth: distance to L4 per step, in the plane and along the spine alone. Right, what the
loop was actually minimising — no unit, neutral ink, and a panel of its own rather than a
second axis, because on this route it falls while the distance grows and one axis
carrying both would hide exactly that.

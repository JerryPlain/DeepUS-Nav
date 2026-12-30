# Run tools

Operator-side scripts for a real-robot session. None of them is a ROS node in the launch;
each is run by hand on the inference PC (WS2) from a sourced terminal with `ROS_DOMAIN_ID=15`.

| script | what it does |
|---|---|
| `axis_probe3.py +Y 25` | Surface calibration: jog one base axis in 4-5 steps while it watches the image, and it says whether that axis is in-plane (lateral) or out-of-plane (cranio-caudal) and prints the `basis_mm` column. |
| `live_watch.py` | One line a second: robot displacement next to image shift, to see whether the picture responds to motion at all. |
| `demo3_log.py run01` | Logs every inference tick (expected cost, proposed move) and every jog to `demo3_run01.csv`; prints start/end/minimum cost on Ctrl-C. |
| `auto_cli.py run` | **The one to use for an autonomous run.** `a` starts the console recording and arms the loop; `s 2` / `i 0.5` retune step and interval live; `d` or `q` stops. Whatever stops the loop stops the recording, and both are printed. Each run is one bundle in `~/deepusnav_videos`: `.mp4`, `.json` (config), `.csv` (cost per tick). |
| `fan_fit.py --depth-cm 10 --probe-radius-mm 60` | Measures the convex probe's sector on the live picture while the probe moves for 20 s, shows what the encoder would see after resampling into the atlas's linear-array window, and `--apply` sets the running node's rectifier without a restart. Re-run after changing the crop or the scanner depth. |
| `mark_target.py --note "..."` | Plants the truth: hold the probe over L4 by hand and record the robot's pose there. Every later run is scored against it with the closed-loop metrics. Redo it whenever the phantom moves. |
| `plot_run.py <run.csv> --out DIR` | Draws one run: the probe's path in the skin plane and its distance to L4 per step, in the plane and along the spine. PNG and PDF. |
| `evaluate.py` | Scores every run in `recordings/` with `deepusnav.envs.protocol`'s metrics and writes `results.csv` / `results.md`; `auto_cli.py` runs it when a run ends. Atlas and world-model runs are scored the same way, against the planted target. |
| `to_target.py` | Live guidance back to the planted target while jogging by hand: distance left, which axis and how far, with the belief's own number kept visibly apart from it. |
| `track_check.py` | Does the belief follow the probe? Read-only; jog by hand and watch the tracking percentage. Run it before trusting a closed-loop run. |
| `wm_probe.py <frame.npy>` | Asks the world-model route whether its goal cost knows which way L4 is: imagines each candidate one step from a real frame and sweeps one axis at a time. A U-shaped cost along the spine means it ranks by how far an action moves, not by where it goes. Runs on CPU. |
| `stop.py` | Disarms the loop from any terminal. The third way to stop, next to a key in the live view and the console's STOP MOTION — that button stops motion already in flight, these stop the *next* jog. |
| `record_ui.py run01 --auto` | Records the console window to `recordings/<date>__<profile>__<planner>__step..mm_int..s__run01.mp4` with a JSON sidecar of the configuration in effect; `--auto` stops when the auto-jog loop disarms after a run. |

Videos, their json/csv and fan_fit's images go to `recordings/` inside this repository, kept out of git by `.gitignore` (one run is 50 MB); `DEEPUSNAV_RECORDINGS` overrides the place. Bags stay in `~/deepusnav_bags` -- with the ultrasound in them they run to gigabytes.

## Stopping a run

Three ways, in order of how fast they act:

1. **STOP MOTION** on the console — acts on the controller, stops motion already in flight.
2. **Any key in `auto_cli.py`'s live view** — one keystroke, no Enter. Stops the next jog,
   so at most the step in progress completes.
3. **`python stop.py`** from any other terminal — same effect, for when the CLI is buried.

The loop also stops itself: on a spent step or travel budget, on three rejected jogs in
a row, on three steps the arm did not follow, on a plan with a depth component, and when
the cost climbs back up and stays there — which is what a calibration with an inverted
sign looks like from the inside.

**Not on arrival.** The reference runs every episode to its step budget whatever happens
(`USNavEnv.terminate_on_success` is False, its comment reading "their behaviour: run to
timeout"), and `retention@30mm` is defined on the steps *after* the first entry into the
acquisition radius, so an episode that stopped on arrival could not be scored for it at
all. `terminate_on_success: true` in the yaml, or `w` set very large, restores the old
behaviour, and the run's json records it as drift.

That last test reads a median of the last nine ticks, not single samples, and needs
`cost_rise_ticks` (4) of them more than `max_cost_rise_mm` (60 mm) above the run's best
before it fires. Both numbers were set by what the belief does on its own: 10–16 mm peak
to peak with the probe standing still, and 50 mm when the posterior jumps to another
vertebra and back, which is what stopped run 20260921_1647 at step 15 while the probe was
in fact closing on L4. The window matters as much as the threshold — the *best* is as
fragile as the current value, and a three-tick dip dragged a five-tick median down to
34 mm, after which everything read as a rise. `r 60` in the CLI retunes it live; the
trace of that run is a regression test.

Widening it has a price, and it is on the record rather than glossed over: an inverted
calibration is now caught only after the cost has climbed about 120 mm above the run's
best, which at this rig's tracking gain is most of a travel budget. The budget is what
ends such a run in practice. `track_check.py` is the tool for an inverted sign — it
measures the tracking gain in thirty seconds, before a run rather than during one.

## If it drives the wrong way

The expected cost rises instead of falling and the loop disarms itself saying so. The
usual cause is the sign of the cranio-caudal calibration column. Fix it without a
restart: `f` in `auto_cli.py` negates `surface_cranio_caudal_mm` on the running
inference node, resets the belief window, and the run can be armed again.

## If the video comes out empty

The console window has to be wholly on the screen to be captured by its window id: X's
shared-memory grab of a window hanging off an edge fails with `BadMatch` and GStreamer
exits having written nothing, which is how run01 on 2026-09-21 produced a 0-byte mp4
that looked like an encoder problem. The recorder now notices, falls back to capturing
the part of the screen the window covers, and says so; that capture does not follow the
window, so do not drag the console mid-run. gst's own output is kept next to the video
in `<name>.gst.log`, and `a` refuses to arm when no recording started (`a!` arms anyway).

## Are these the reference settings?

Yes, and every recording now says so -- each route against its own reference. An
atlas run is held to the belief's constants (`window` 3, `k` 32, `h_mm` 10) and the CEM's
(300 samples, 10 steps, top-30, seed 0), which match `ActionCEMPolicy` and the closed-loop
experiment's defaults. A world-model run is held to DINO-WM's planning constants (horizon
5, 300 samples, 10 steps, top-30, five actions taken, momentum 0) and the appearance
goal's `k` of 5. `auto_cli.py` compares whichever applies at arm time, prints any
difference, and writes both the comparison and the standing deviations into the run's json.

The standing deviations cannot be closed by editing the yaml, which is why they are
listed rather than compared: the planned rotation is never commanded here, depth is never
commanded, and the run stops on budgets and safety rules the simulated episode has no
analogue for. The step budget is the one number an operator is expected to differ on —
the experiment allows 60, the rig ships with 40.

## Running a DINO-WM world model instead of the atlas

Three things can drive the loop, and the launch's `model:` argument picks one. Everything
else -- the target, the calibration, the budgets, the CLI, the recording, the scoring --
is the same, which is the point: the routes are meant to differ in one thing.

| `model:=` | what drives | checkpoint | frozen encoder | feature |
|---|---|---|---|---|
| `atlas` | the population atlas and its retrieval belief | (none; the index) | `vjepa2_vitl` | 16 x 1024 pooled |
| `vjepa` | a DINO-WM world model | `vjepa2_dino_wm_main.pt` | `vjepa2_vitl` | 1024 per patch |
| `dino` | a DINO-WM world model | `dinov2_dino_wm_main.pt` | `dinov2_vits14` | 384 per patch |

Both world models are the same recipe and the same architecture -- DINO-WM, 4 frames, 256
patches, MSE, `normalize_reps` off -- trained over a different frozen encoder. Saying
"the V-JEPA2 world model" or "the DINOv2 world model" names the encoder, not two
different methods. `dino` is the smaller of the two: 81 MB against 210 MB.

```bash
# the atlas route, as before
ros2 launch rus_wm deepusnav_console.launch.py model:=atlas

# DINO-WM over the V-JEPA2 encoder, with the deployable appearance goal
ros2 launch rus_wm deepusnav_console.launch.py model:=vjepa

# the same, with the one-step planner instead of CEM
ros2 launch rus_wm deepusnav_console.launch.py model:=vjepa wm_planner:=greedy

# DINO-WM over the DINOv2 encoder. The appearance goal does not fit this encoder,
# so it needs a goal picture -- the oracle protocol, recorded as such.
ros2 launch rus_wm deepusnav_console.launch.py model:=dino wm_goal:=image
```

Then the same session as always: `to_target.py` to start on the spine, `auto_cli.py run`,
`a` to record and arm, `d` or Ctrl-C to stop.

**The goal.** `wm_goal: atlas_appearance` is the deployable goal: the distance in
the bank's pooled feature space to the five nearest of 1998 bank frames taken within
15 mm of the population L4, from 170 training patients and none of them this phantom.
That set was pooled from `vjepa2_vitl` features and is 16 x 1024 = 16384-d, so it fits
`model:=vjepa` and cannot fit `model:=dino`, whose pooled grid is 16 x 384 = 6144-d. The
node says exactly that and refuses to start, rather than failing on the first tick with a
shape error. To run the DINOv2 world model, set `wm_goal: image` and `goal_image_path` to
a frame you took at L4 -- that is the published baselines' `image_goal` protocol, an
oracle, and the run's json records it as one. There is no DINOv2 appearance goal set,
because the atlas index it would come from was built over V-JEPA2 features.

**The planner.** `wm_planner: cem` is MPC around the cross-entropy method with DINO-WM's
constants (horizon 5, 300 samples, 10 optimisation steps, top-30), scoring the last
imagined frame and executing five actions before it replans. `greedy` is the
one-step ablation: eight random candidates plus a no-op, imagined one step. The warm-up
prints how long one plan took on this machine and warns if it exceeds what its five
queued actions cover -- a pause while it plans is the reference's own cost, not a fault.

**What you lose is the millimetres.** The atlas route believes a distance to L4 and the
console shows it; the world model descends a latent goal cost with no unit at all. So on
this route the loop's arrival test and its wrong-way test are inactive, and the header
and the csv show `cost ... (latent)` instead. Everything else still stops the run: the
step and travel budgets, the follow-through check, the lateral bound, and any jog the
adapter refuses. **Scoring does not change** -- both routes are scored against the
planted target by `mark_target.py`, which is the only comparison between them that means
anything. In `results.md` the loop's own view is in the `own view` column, in millimetres for
the atlas and in latent units for the world model, and the two are never averaged.

## Who decides the step

The policy does. Its action is bounded to `[-1, 1]` and scaled by the reference's own
`ACTION_SCALE`, so under the 1.5 mm calibration it reaches 4.24 mm and no further; it
saturates there while the target is far away and shrinks its own step within a few mm of
it (4.24 mm at 6 mm out, 3.0 at 3 mm, 1.0 at 1 mm). `max_step_mm` is a ceiling on top of
that, not the step itself — set it below 4.24 and every tick is the operator overriding
the policy, which is why the yaml ships at 4.5, `s` says so when you go under, and the
run's json records it as drift.

The same goes for the direction looking stuck. Far from the target it does not change:
in a noiseless simulation of the whole approach the proposal is identical for the first
23 steps and only starts varying inside 30 mm. Ninety millimetres out, twenty-four
millimetres of travel does not change which way the target lies.

## When the loop walks in a straight line and nothing changes

Run 20260921_1231 spent 47 steps and 199 mm of commanded travel with the same proposal
every tick and the expected distance ending 7 mm *worse* than it started. Read from its
bag, three separate things were wrong, and it is worth checking them in this order.

**Did the arm do what it was told?** Commanded +141 / -141 mm; executed +44.6 / -154.2.
The X component decayed from 1.67 mm to 0.66 mm a step as the arm ran out of reach, so
the executed direction drifted from the commanded 45 degrees to 74. The loop now measures
this: it compares the pose before and after each jog and stops after
`max_unfollowed_jogs` steps that deliver less than `min_execution_fraction` of what they
asked for. The run ended on the workspace edge instead -- target X 0.8004 m against the
adapter's 0.8 m ceiling, three times, which is the "3 jogs rejected" disarm.

**Did the belief follow the probe?** It did not. The arm moved 160 mm; the belief's
estimated offset to L4 moved 30 mm, in an unrelated direction. The estimate comes from
image retrieval, not dead reckoning, so if retrieval does not track the probe the
direction to the target never changes and the loop is open-loop by construction. Check
this before another closed-loop run with `track_check.py`, which prints it per tick
beside what the arm actually did and what the estimate would have done if retrieval
tracked the probe. Replayed over that run's own bag it reports **-2%**: the arm moved
120 mm, the estimate moved 30 mm, and not in the direction the probe went.

Worth knowing while reading those numbers: the atlas reports its own held-out
localisation error in every message, and here it is `heldout_median_mm` 26.3 and
`heldout_mean_mm` 32.1 -- both larger than the 20 mm arrival tolerance the loop stops on.

## The bags had no ultrasound in them

Every bag recorded before 2026-09-21 holds zero frames of `/frame_grabber/us_img`, the
one stream the experiment is about. `us_screen_pub` publishes best effort; the zenoh
bridge advertises the same topic reliably; rosbag2 chose its subscription QoS from the
offered profiles, went reliable, and a reliable subscriber of a best-effort publisher
receives nothing. The bag's own `metadata.yaml` records the QoS it saw, which is how this
was found. The console now writes a QoS override file and passes it to `ros2 bag record`,
verified against the live publisher with the bridge up. Expect about 14 MB/s of bag: a
five minute run is roughly 4 GB.

## The probe is convex, the atlas is linear

Every one of the atlas's 90,800 frames was rendered with SonoGym's linear array: a
Cartesian rectangle 75 mm wide by 100 mm deep at 0.5 mm per pixel. The probe on the rig is
a curved array and the scanner draws a sector. A metric head that has only seen
rectangles reads a sector as noise -- the 5 % tracking measured on 2026-09-21.

`rectify_fan` in the inference node resamples the sector into that window before the
encoder sees anything. The scanner's display is already scan-converted, so inside the
sector every pixel is a Cartesian millimetre position; a 75 x 100 mm rectangle whose top
edge touches the face arc at its centre is what a linear array on that skin point would
have imaged, up to speckle statistics, depth-dependent resolution and the obliquity of
the fan's outer beams -- which is why this is a measurement to run, not a fix to assume.

To set it up, with the launch running and the probe on the phantom:

    python fan_fit.py --depth-cm <D> --probe-radius-mm <R> --apply    # the scanner's depth
                                                   # readout; R is stamped on the probe

It collects the brightest value of every pixel for 20 s while you move the probe, fits the
fan on that picture, pins millimetres per pixel from the depth and refuses it when the
radius contradicts it, writes `overlay.png` (the fit and the window drawn on the brightest
picture) and `rectified.png` (what the encoder gets) under
`recordings/fan_fit/`, and `--apply` pushes the numbers to the running node. The
status line then reads `rectified 87%` -- the percentage is how much of the window the
sector actually fills. `RAW FAN (rectifier unset)` means the fit has not been done; the
run's json records which it was. Set the scanner depth to 10 cm or more first: the
window is 100 mm deep and whatever the fan does not reach is black.

Then `track_check.py` again. That percentage, against the 5 % measured on the raw
sector, is the answer to whether the geometry was the problem.

### Measured, 2026-09-21, after rectification

Hand sweep of 58 mm along the spine with the rectifier in effect (fan fitted on the
convex crop, 0.199 mm/px at an assumed 60 mm probe radius). Stationary noise floor:
3.1 mm mean, 7.8 mm max over 15 ticks (7.0 / 11.7 on the raw sector). Tracking in the
> 30 mm part of the sweep: 37-52 %, mean 45 %, against 5 % on the raw sector. The
cranio-caudal component of the estimate moved -23 mm for -58 mm of probe, monotonically
and in the right direction: a gain of about 40 %. The expected distance fell 71 -> 56 mm
over the sweep. Two things were not right: the lateral component drifted 37 mm while the
probe moved 3 mm in X, and the moment the probe stopped the estimate fell back (-4 %,
-12 %) and the cost rebounded to 78-83 mm -- with K = 3, a stationary window is three
frames at one place and the odometry that had been sharpening it is gone.

So the geometry was most of the problem and not all of it. Good enough to arm a trial
run with every guard on and expectations set for a staircase, not a straight line.

(Added 2026-12-29: this fit was wrong. On the scanner's depth ticks the scale is 0.164 mm/px,
so the window was 62 x 83 mm and began 14 mm below the face; `docs/deployment.md`, section 6.
The tracking above was measured with that window.)

## Why the world model walked away from L4

Run `20260921_1856`, `model:=vjepa` with the greedy planner and the appearance goal, spent
47 steps walking 83 mm **away** along the spine while its goal cost went *down*, from 157
to 143. The atlas, on the same rig, the same calibration and the same target an hour
earlier, proposed spine components spanning -3.0 to +3.0 mm, moved toward L4 and passed
it. So the basis, the signs and the action mapping are not the difference. The
proposal itself was: over 47 steps the world model chose 2 of its 8 candidates and never
once proposed a negative spine component.

`wm_probe.py` answers why, on one live frame. Sweeping the spine axis alone and imagining
one step:

| action along the spine | goal cost |
|---|---|
| -1.00 | 99.9 |
| -0.50 | 109.2 |
| 0.00 (stay) | 127.6 |
| +0.50 | 102.8 |
| +1.00 | 98.6 |

**The cost is a U, not a slope.** Both extremes score best and standing still scores worst,
so what it rewards is how far the action moves, not where it goes. The two ends differ by
1.3 on a range of 32 -- about 4% -- and that tiebreak is the entire reason the probe went
caudal rather than cranial. With a candidate set drawn once from seed 0, of which 5 of the
7 real moves have a positive spine component, the tiebreak landed the same way every tick.

Two more numbers from the same frame say how far the route is outside what it was trained
on. Sweeping rotation gives the **widest** range of the three axes, 41, and this rig never
commands rotation at all -- so most of what separates the candidates is an axis with no
physical effect here. And the frame itself costs 147 while every imagined frame costs
96-128: passing it through the predictor with a **zero** action already moves it 20 closer
to the goal set than the encoder put it. The goal set is built from encoded bank features
and the cost is applied to predicted ones, and on this phantom those two do not live in
the same place.

The run's own trace says the same thing without the world model in the way. `cost_latent`
in the csv is the goal cost of the **real** frame, not an imagined one, and over the run's
78 ticks it correlates with the true distance to L4 at **r = -0.69**: the further the probe
got, the better the cost said it was doing. A planner minimising this, however good its
model and however long its horizon, walks away. One caveat on that number -- the probe
spent the whole run between 112 mm and 191 mm from L4 and never came near it, so what is
measured is the cost's behaviour far away, not whether there is a basin at L4 at all. The
test for the basin is to jog across L4 by hand and log the cost against the truth.

None of this is the rig misbehaving, and there is nothing in the loop to fix. It is what
this world model does on a real convex probe on a phantom, rectified into a window whose
statistics are not the renders it was trained on. It is worth recording as the result it
is, and `wm_probe.py` is the check to re-run before reading anything into a world-model
run: a cost that is U-shaped along the spine cannot navigate, whatever the planner.

## Scoring runs the way the reference does

`recordings/results.md` is the ledger: one row per run, and per configuration (profile,
planner, rectified) the reference's aggregate -- `succ@5/10/20` on the best error,
`hit@30` and `retain@30` (acquisition and retention over the next 5 steps), `level`,
best and final error, gain. The names, thresholds and arithmetic are those of
`deepusnav.envs.protocol.episode_metrics` / `aggregate` (`rus_wm/run_metrics.py`, with a
parity test against the reference), so an atlas row here reads against a `dino` or
`vjepa` row here, and against the simulation tables.

The simulator knows the true distance to the target; the rig has to be told once.
Hold the probe over L4 by hand and run `mark_target.py` -- from then on `auto_cli.py`
logs the robot's pose at every tick and scores the run when it ends. Without a planted
target a run gets only `belief_*` numbers: the loop's own expected distance, which is
what it minimised and what the operator watched, and is not a measurement.

Two things the simulator has that the rig does not: rotation is never commanded, so no
rotation error is reported; and there is no detector for "L4 is in the frame", so
`level` is a geometric proxy -- final error within 37.5 mm laterally and 20 mm along the
spine -- and is labelled as one.

To compare planners, run each under the same target with the same `n`/`t` and let the
ledger group them: `model:=atlas` for the atlas route, `model:=dino` or `model:=vjepa`
for the world-model route.

## The arm has to be able to get there

Near full extension an FR3 loses the radial direction before any joint reaches a limit.
Measured on 2026-09-21 with the TCP 0.78 m from the base and the elbow at -27 degrees: a
5 mm base-X jog moved the probe 1.2 mm in X and 2.0 mm in Y, i.e. 99 % along the tangent
and 3 % along the radial, with every jog "accepted".

Nothing blocks the operator over this. `max_reach_m` ships at 0, no limit, because the arm
is the operator's to drive; set it to about 0.72 on an FR3 and the adapter refuses outward
targets beyond it instead -- never the way back, whatever distance the arm is already at.
What happens either way: every jog status carries `reach_m`, `auto_cli.py` says at arm
time when the TCP is past 0.70 m, and the loop stops a run whose steps come back under
half of what they asked for. Place the phantom so that L4 and 120 mm either side of it lie
inside 0.65 m of the base and none of it arises; `axis_probe3.py +X` and `+Y` should then
both come back with the robot displacement on the commanded axis alone.

## Ctrl-C has to stop the arm

It did not, until 2026-09-21. rclpy installs its own SIGINT handler, which tears the
context down before the process sees a KeyboardInterrupt, so the disarm that followed
failed with "the given context is not valid" -- and run 20260921_1655 went on issuing
jogs for twelve more steps and 51 mm after the CLI had died, stopping only when the
travel budget ran out. `auto_cli.py` now initialises rclpy with
`SignalHandlerOptions.NO` and handles the signal itself, which leaves the context alive
long enough to disarm and finalise the recording; a disarm that still fails says so and
names the two backstops. Verified against the running node: with rclpy's handler the
service call raises RCLError, without it the loop disarms.

A second Ctrl-C during the teardown used to abort the process with a core dump: the
interrupt landed between shutting the executor down and joining its thread, so the
context went away with the spin still inside it. Each teardown step now runs to
completion whatever arrives. That one is fixed by inspection and a clean-exit smoke test
rather than by reproducing it -- a KeyboardInterrupt out of a blocking `input()` needs a
real terminal, which a harness driving a pipe never provides.

If a terminal running a loop ever dies, `python stop.py` from any other terminal is the
fastest way to be sure, and the console's STOP MOTION is the one that stops motion
already in flight.

## Keeping the probe near the spine

The planner's lateral component is saturated like everything else, so it can drive in one
direction for as long as the belief's lateral estimate stays on one side of zero — which
on this rig it does, because that estimate does not respond to lateral motion. Run
20260921_1655 started laterally aligned with L4 and ended 57 mm off it, which on a lumbar
phantom is off the spine, while its cranio-caudal error went from 59 mm to 2.

`max_lateral_excursion_mm` (25 mm) bounds how far sideways the probe may be driven from
the pose the run was armed at — the operator puts it on the spine before arming, so that
pose is the line. It bounds the axis rather than removing it: at the limit the lateral
component is held at zero and the reason says so, and motion back toward the line is
always allowed however far out the probe is. `lateral_gain` is the blunter instrument
next to it: 1 is the plan as the policy wrote it, 0 holds the probe to its line for a
diagnostic run, and anything but 1 is recorded as drift from the reference.

Whether the lateral estimate is broken or merely uninformative is not yet decided —
run 20260921_1655 cannot say, because its X and Y displacements were exactly collinear.
Jog **only** +X by 40–50 mm with `track_check.py` running and watch the first component
of the belief's change: following it means the axis works, sitting still means no
information, moving the other way means an inverted sign and a real bug.

### The lateral axis, measured on its own

2026-09-21, a hand jog of +47.3 mm in base X alone, with Y and Z held to under a
millimetre — the single-axis test run 20260921_1655 could not supply, its X and Y having
been exactly collinear:

| axis | should move | did move |
|---|---|---|
| lateral | **+47.9 mm** | **−11.1 mm** |
| depth | +0.0 | −11.0 |
| cranio-caudal | −0.8 | **−61.1 mm** |

A purely lateral motion is read as a change of vertebral level, and 97 % of the belief's
change lands on the axis that should not have moved. Not a sign error: an inverted
lateral column would give −47.9 lateral and nothing in cranio-caudal. Not swapped axes
either, since `axis_probe3.py +Y` reads cleanly out-of-plane and a +74.7 mm cranio-caudal
sweep moved the cranio estimate +31.5 mm, the right way — so +47 mm of *lateral* moves
that estimate twice as far as +75 mm of cranio-caudal does.

The physical reading is that 47 mm across a lumbar spine takes the probe off the spinous
process altogether, and the nearest atlas neighbours to that picture are frames from
other levels. Within the first 6 mm the lateral component did follow (+2.1, +3.6, +4.4
against +1.4, +3.0, +5.9) but that is under the 6–10 mm noise floor; by 8 mm it had
already inverted. So: no usable lateral tracking above the noise, and lateral motion
corrupts the cranio-caudal estimate more than cranio-caudal motion moves it.

### Start on the spine

The runs of 2026-09-21 that scored badly in the plane all began 50-75 mm to one side of
L4, and the loop cannot take that out: there is no lateral information in the belief to
correct with. Off the spine the belief is not merely uninformative but misleading -- run
20260921_1747 opened with a reading of 19 mm while the probe was 110 mm from L4, because
a picture that is not a spine cross-section retrieves whatever happens to resemble one.
That 19 mm became the run's best, and the guard stopped the run 22 steps later for "going
the wrong way" while the probe was in fact closing on L4 along the spine, 92 mm to 26.

So the lateral offset is set by hand before arming, and only then. `to_target.py` until
it reads the arrival mark, then back off along Y alone for a start position. The one run
that began on the line, 20260921_1655, finished 1.7 mm from L4 along the spine -- where its
travel budget ran out, not because it had arrived.

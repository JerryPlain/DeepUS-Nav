# Closed-loop navigation to L4 — two routes, one rig

Real-robot runs on 2026-09-21: Franka FR3 with a convex ultrasound probe on a lumbar
phantom, Jetson, ROS 2. Both folders hold one run each, recorded the same evening against
the same phantom, the same hand-planted L4 target and the same surface calibration.
Everything about the loop is shared — budgets, guards, step size, the rectifier that
resamples the convex sector into the atlas's linear-array window, the recording and the
scoring. **The model is the only thing that differs.**

| | `atlas/` | `world_model/` |
|---|---|---|
| what drives | population atlas + retrieval belief | DINO-WM world model over V-JEPA2 |
| planner | one-step CEM over the belief | one-step look-ahead (the greedy variant) |
| goal | the population L4 target in `spine_cpr` | 1,998 bank L4 views, nearest k = 5 |
| initial error along the spine | 70.3 mm | 95.3 mm |
| **best along the spine** | **1.2 mm** | 95.3 mm (its first step) |
| final along the spine | 22.9 mm | 178.0 mm |
| succ@10 along the spine | **yes** | no |
| hit@30 along the spine | **yes** | no |
| steps | 60 (budget) | 47 (arm stopped following) |

Neither route succeeds in the plane, and for the same reason: this rig's atlas localises
**along** the spine and not **across** it, so the lateral offset is whatever the operator
set by hand before arming and stays there. Read the spine column.

The world-model run did not merely fail to improve — it walked 78 mm further away while
its own goal cost went down. `world_model/README.md` has the measurement that explains
it: the goal cost along the spine is U-shaped, so it ranks actions by how far they move
rather than by where they go, and the direction is settled by a 4% tiebreak.

Both routes are trained on the same simulated data and both cross the same gap to real
ultrasound. One crosses it.

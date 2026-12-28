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
| start, along the spine | 70.3 mm before L4 | 95.3 mm before L4 |
| **end, along the spine** | **22.9 mm beyond L4** | 178.0 mm before L4 |
| closest, along the spine | 1.2 mm, while passing L4 | 95.3 mm (its first step) |
| succ@10 along the spine | yes, while passing | no |
| hit@30 along the spine | yes | no |
| steps | 60 (budget) | 47 (arm stopped following) |

**Neither route finds L4 on the phantom.** The atlas run passes it: it crosses the level of L4
without stopping and ends 23 mm beyond, and its own estimate of the distance does not follow the
probe (`atlas/README.md` has the numbers). The world-model run moves away. Neither corrects the
lateral offset, which is whatever the operator set by hand before arming, so the error in the
plane stays large whatever happens along the spine.

The world-model run did not merely fail to improve — it walked 78 mm further away while
its own goal cost went down. `world_model/README.md` has the measurement that explains
it: the goal cost along the spine is U-shaped, so it ranks actions by how far they move
rather than by where they go, and the direction is settled by a 4% tiebreak.

Both routes are trained on the same simulated data and see the same real ultrasound. Closing the
gap between the two is still open.

**Correction, 2026-12-29.** Earlier versions of these pages said that the atlas localises along the
spine on this rig and closed the distance to 1.2 mm. The log does not support the first, and the
second was the closest point while passing L4. The window cut out of the live picture was also
smaller than stated (`docs/deployment.md`, section 6).

"""Can a retrieved neighbour's own-L4 offset be transferred to the query patient?

    PYTHONPATH=src python scripts/experiments/probe_target_relative.py

**Offline diagnostic, not a policy.** It reads the val patients' own L4 coordinates, which
no deployable policy may see; it exists to decide a design question and its numbers are
reported as analysis, never as a result.

The question. The bank stores each training frame's absolute canonical coordinate `u_j`,
and the belief policy scores an action by the expected distance of the moved belief to the
population target `mu_L4`. A natural alternative is a *target-relative* bank that also
stores `delta_j = u*_{L4,j} - u_j`, the displacement from that frame to its own patient's
L4, and scores by how well an action matches the retrieved neighbours' displacements.

Why the two are the same here. Writing `eps_j = u*_{L4,j} - mu_L4` and `u_hat = sum_j w_j
u_j` for the retrieved position estimate,

    delta_hat = sum_j w_j delta_j = mu_L4 + eps_hat - u_hat,   eps_hat = sum_j w_j eps_j,

so the target-relative estimate differs from what the policy already computes by exactly
`eps_hat`. This script measures whether `eps_hat` carries anything: it compares the error
of predicting `eps_test` with `eps_hat` against the error of predicting it with zero, which
is what assuming the population target does, and against a control that keeps the same
neighbours and weights but permutes which owner each row's offset came from.

The answer, measured: `eps_hat` is nearly constant -- its spread across patients is an
order of magnitude smaller than the spread it is trying to predict -- because a query's k
neighbours come from dozens of different training patients, so any per-patient label
averages to the population mean. The companion ceiling, below, shows a single neighbour's
label is *worse* than the population mean by about sqrt(2), being a difference of two
independent offsets. The target-relative bank is therefore not built.
"""

import argparse, importlib.util, json, sys, time

# This one takes no options: it is a single measurement, and the answer is in the module
# docstring. The parse is here so that `--help` prints that docstring and exits before the
# imports below, like every other script in scripts/ -- tests/test_scripts.py checks it.
argparse.ArgumentParser(description=__doc__,
                        formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()

import numpy as np, torch  # noqa: E402
sys.path.insert(0, "src")
from deepusnav import splits as split_lib
from deepusnav.modes import get_mode
from deepusnav.envs.usnav_env import NavTask
from deepusnav.us.reslice import LinearArrayGeometry
from deepusnav.models.atlas_probe import load_metric_index, representation, retrieve_neighbours, neighbour_weights
spec = importlib.util.spec_from_file_location("at", "scripts/experiments/atlas_target.py"); at = importlib.util.module_from_spec(spec); spec.loader.exec_module(at)

rng = np.random.default_rng(0)
tgt = json.load(open("results/atlas/target_spine_cpr.json"))
mu, scale = np.asarray(tgt["mu"], float), np.asarray(tgt["scale_mm_per_unit"], float)
head, bank_z, bank_u, meta = load_metric_index("results/atlas/heads/vjepa2_vitl__grid4x4__metric.pt", "cpu")
bank_z, bank_u = np.asarray(bank_z), np.asarray(bank_u)
owner_idx = np.asarray(meta["bank_owner"]); owner_pids = list(meta["owner_pids"])
val = split_lib.load(get_mode("main").split).subjects("val")
task, geom = NavTask(), LinearArrayGeometry(pitch_mm=0.5, n_lat=150, n_ax=200)

t0 = time.time()
need = sorted(set(owner_pids[i] for i in np.unique(owner_idx)) | set(val))
eps = {}
for n, pid in enumerate(need):
    u, _, _, _ = at.goal_in_canonical(pid, task, geom, "spine_cpr")
    eps[pid] = u - mu
    if n % 60 == 0: print(f"  goals {n}/{len(need)}  {time.time()-t0:.0f}s", flush=True)
eps_bank = np.stack([eps[owner_pids[i]] for i in owner_idx])          # (90800, 3) per bank row
train_eps = np.stack([eps[p] for p in need if p not in set(val)])
print(f"\nbank owners' eps: mean(mm) {np.round(train_eps.mean(0)*scale,1)}  std(mm) {np.round(train_eps.std(0)*scale,1)}  |eps| median {np.median(np.linalg.norm(train_eps*scale,axis=1)):.1f} mm")

perm = rng.permutation(len(np.unique(owner_idx)))
uniq = np.unique(owner_idx); shuf_map = dict(zip(uniq, uniq[perm]))
eps_bank_shuf = np.stack([eps[owner_pids[shuf_map[i]]] for i in owner_idx])

rows = []
for pid in val:
    z = np.load(f"data/out/main/latents_wm/vjepa2_vitl/val/{pid}.npy", mmap_mode="r")
    take = np.sort(rng.choice(len(z), min(120, len(z)), replace=False))
    feats = representation(np.asarray(z[take]).astype(np.float32), "grid4x4").reshape(len(take), -1)
    q = np.asarray(head.embed(feats))
    d, i = retrieve_neighbours(bank_z, q, k=32, device="cpu")
    w = neighbour_weights(d)                                               # (n, 32)
    eps_hat = (w[:, :, None] * eps_bank[i]).sum(1)                         # (n, 3)
    eps_hat_shuf = (w[:, :, None] * eps_bank_shuf[i]).sum(1)
    et = eps[pid]
    e_abs = np.linalg.norm(et * scale)
    e_rel = np.linalg.norm((et - eps_hat) * scale, axis=1).mean()
    e_shf = np.linalg.norm((et - eps_hat_shuf) * scale, axis=1).mean()
    n_own = len(np.unique(owner_idx[i]))
    rows.append((pid, e_abs, e_rel, e_shf, eps_hat.mean(0), et, n_own))
    print(f"  {pid}  |eps_test| {e_abs:5.1f}  rel {e_rel:5.1f}  shuffled {e_shf:5.1f}  owners/query {n_own:3d}", flush=True)

# The ceiling: idealise the retrieval so the neighbour sits exactly on the query, and the
# remaining error is |eps_owner - eps_test| for a single neighbour, or |mean(eps) - eps_test|
# once many are averaged. Reported because it bounds the label itself rather than this
# index's accuracy: if a perfect neighbour match cannot beat the population mean, no better
# retrieval can rescue the target-relative form.
_bank_eps = np.stack([eps[p] for p in need if p not in set(val)])
_single = np.array([np.linalg.norm((eps[o] - eps[v]) * scale)
                    for v in val for o in rng.choice([p for p in need if p not in set(val)], 40, replace=False)])
_avg = np.array([np.linalg.norm((_bank_eps.mean(0) - eps[v]) * scale) for v in val])
print(f"\n=== oracle-neighbour ceiling (neighbour assumed at the query's exact position), mm ===")
print(f"one neighbour's delta_j:          median {np.median(_single):5.1f}  mean {_single.mean():5.1f}")
print(f"many neighbours averaged:         median {np.median(_avg):5.1f}  mean {_avg.mean():5.1f}")

A = np.array([r[1] for r in rows]); R = np.array([r[2] for r in rows]); S = np.array([r[3] for r in rows])
print(f"\n=== 42 val patients, mm ===")
print(f"assume population target (current):   |eps_test|            median {np.median(A):5.1f}  mean {A.mean():5.1f}")
print(f"target-relative retrieval:            |eps_test - eps_hat|  median {np.median(R):5.1f}  mean {R.mean():5.1f}")
print(f"shuffled-owner control:               |eps_test - eps_shuf| median {np.median(S):5.1f}  mean {S.mean():5.1f}")
print(f"patients where target-relative is better than population target: {(R < A).sum()}/42")
EH = np.stack([r[4] for r in rows]); ET = np.stack([r[5] for r in rows])
for ax, name in enumerate(("x (lateral)", "y", "z (cranio-caudal)")):
    c = np.corrcoef(EH[:, ax], ET[:, ax])[0, 1]
    print(f"corr(eps_hat, eps_test) axis {name:18s}: {c:+.2f}   (eps_test std {ET[:,ax].std()*scale[ax]:.1f} mm, eps_hat std {EH[:,ax].std()*scale[ax]:.1f} mm)")

"""Ask the world-model route whether its goal cost knows which way L4 is.

    python wm_probe.py <frame.npy>        # a rectified frame, e.g. from grab_frame

Runs on CPU so a live node keeps the GPU.  Takes one real rectified frame off the rig,
imagines every candidate one step, and prints three things:

1. **the spread over the eight candidates**, against the cost of the frame itself;
2. **the imagined cost against a real one** -- if every imagined frame scores far better
   than any frame the probe ever actually produces, the model is imagining its way to the
   target rather than steering there;
3. **a sweep along one axis at a time**.  This is the one that answers "why did it walk
   the wrong way".  A cost that knows the direction is monotonic along the spine: worse
   one way, better the other.  A cost that is U-shaped -- best at both ends, worst in the
   middle -- is ranking by how far the action moves, not by where it goes, and the sign is
   then decided by whatever tiny difference separates the two ends.

Run on 2026-09-21 against `vjepa2_dino_wm_main.pt` and the 15 mm appearance goal set, on a
live frame of the lumbar phantom, this printed a U with its two ends 1.3 apart on a range
of 32, and rotation -- which this rig never commands -- with the widest range of the
three axes.  See tools/README.md, "Why the world model walked away from L4".
"""
import os, sys, numpy as np
from pathlib import Path
ROOT = Path(os.environ.get("DEEPUSNAV_ROOT", "~/deepusnav")).expanduser()
os.environ.setdefault("TORCH_HOME", str(ROOT / "checkpoints/torch"))
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT))
sys.path.insert(0, ".")
os.chdir(ROOT)
import torch, importlib.util
from deepusnav.models.world_model import LatentWorldModel, load_weights
from deepusnav.models.world_model_data import ActionStats, as_unit_interval, letterbox
from rus_wm.wm_planner import AppearanceGoalCost, GreedyPlanner, command_from_raw

dev = "cpu"
blob = torch.load(ROOT / "checkpoints/robot/vjepa2_dino_wm_main.pt", map_location=dev, weights_only=False)
wm = LatentWorldModel(**blob["config"]).to(dev); load_weights(wm, blob["state_dict"]); wm.eval()
stats = ActionStats.from_dict(blob["action_stats"])
spec = importlib.util.spec_from_file_location("_enc", ROOT / "scripts/data/cache_latents.py")
mod = importlib.util.module_from_spec(spec); sys.modules["_enc"] = mod; spec.loader.exec_module(mod)
enc, size, patch, key = mod.load_encoder(blob["encoder"], dev)

goals = np.load(ROOT / "checkpoints/robot/atlas/goal_feats_15mm.npy", mmap_mode="r")
cost = AppearanceGoalCost(goals=torch.as_tensor(np.asarray(goals, np.float32)), k=5)

def encode(img):
    x = letterbox(torch.from_numpy(as_unit_interval(img))[None], size, patch)
    with torch.inference_mode():
        return enc.forward_features(x.to(dev))[key][0].float()

def imagine(z, raw):
    cmd = command_from_raw(np.asarray(raw, np.float32))
    a = torch.from_numpy(np.asarray(stats.normalize(cmd), np.float32))[:, None].expand(-1, 2, -1)
    with torch.inference_mode():
        return wm(z[None, None].expand(len(cmd), 2, -1, -1), a).predicted[:, -1]

img = np.load(sys.argv[1])
z = encode(img)
now = float(cost(z[None])[0])
print(f"\ncost of the current frame: {now:.3f}")

p = GreedyPlanner(predict=None, seed=0); p.reset()
c = cost(imagine(z, p.actions))
print("\nthe eight candidates, each imagined one step ahead:")
for i, (a, v) in enumerate(zip(p.actions, c)):
    mark = "  <-- would be chosen" if i == int(np.argmin(c)) else ""
    print(f"  {i}: along spine {a[1]:+.2f}  rotation {a[2]:+.2f}  ->  cost {v:.3f}{mark}")
print(f"\ncost range over the eight candidates: {c.max() - c.min():.4f}   "
      f"relative to the current cost: {(c.max()-c.min())/now*100:.3f}%")
print(f"imagined cost {c.min():.1f} vs real frame {now:.1f}  ->  difference {now - c.min():+.1f}")

print("\nmoving only the along-spine axis, to see whether the cost has a direction:")
sweep = np.zeros((9, 3), np.float32); sweep[:, 1] = np.linspace(-1, 1, 9)
cs = cost(imagine(z, sweep))
for a, v in zip(sweep[:, 1], cs):
    print(f"  along spine {a:+.2f} -> {v:.3f}")
print(f"  range {cs.max()-cs.min():.4f}, minimum at along spine {sweep[int(np.argmin(cs)),1]:+.2f}")

print("\nmoving only the rotation axis (for comparison; the rig never executes rotation):")
rot = np.zeros((9, 3), np.float32); rot[:, 2] = np.linspace(-1, 1, 9)
cr = cost(imagine(z, rot))
print(f"  range {cr.max()-cr.min():.4f}, minimum at rotation {rot[int(np.argmin(cr)),2]:+.2f}")

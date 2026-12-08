"""What each atlas integration *is*: its cost, what it consumes, and where it came from.

An atlas can enter a navigation system in more than one place, and the places are not
variations on a theme -- they consume different things and fail for different reasons. Each
one is a row of `INTEGRATIONS` below, carrying the reference it comes from and, where the
method is ours, saying so.

Two columns decide how a number is read, and both are easy to lose once the methods sit in
one table:

``needs``
    What has to exist at *deployment* for the method to run at all. `bayes` needing a pose
    to look the prior up with is not a flaw in it, but it makes a deployable `bayes` a
    *composition* -- localiser for the prior, classifier for the evidence -- so it is scored
    on a ladder with each half given and then learned. Reporting only the top of that
    ladder would be reporting an oracle.

``trains``
    Whether choosing this method costs a training run. Four of the six cost nothing: they
    are different arithmetic over a head that is already fitted. Only M3 retrains the
    predictor, and Route B needs a metric head that does not exist yet. That asymmetry is
    the reason M3 was the last one tried rather than the first.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from ..models.world_model import LatentWorldModel, load_weights
from ..models.world_model_data import ActionStats

LUMBAR = ("vertebrae_L1", "vertebrae_L2", "vertebrae_L3", "vertebrae_L4", "vertebrae_L5")
TARGET_INDEX = LUMBAR.index("vertebrae_L4")


# --------------------------------------------------------------------- atlas ----

def load_atlas(path: Path) -> np.ndarray:
    """``P(level | canonical position)`` on the grid, normalised per cell.

    `build_atlas.py` stores mean occupancy per label, which is not a distribution over
    levels: a cell outside the spine has near-zero mass in every channel. Dividing by the
    per-cell total turns it into the categorical prior the Bayesian step multiplies with,
    and leaves cells with no mass uniform rather than undefined.
    """
    blob = np.load(path, allow_pickle=True)
    names = [str(n) for n in blob["label_names"]]
    if tuple(names) != LUMBAR:
        raise SystemExit(f"atlas channels are {names}, expected {list(LUMBAR)}")
    occ = np.asarray(blob["occupancy"], dtype=np.float64)
    total = occ.sum(axis=0, keepdims=True)
    uniform = np.full_like(occ, 1.0 / len(LUMBAR))
    return np.where(total > 1e-12, occ / np.maximum(total, 1e-12), uniform)


def atlas_lookup(prior: np.ndarray, u: np.ndarray) -> np.ndarray:
    """The level prior at canonical coordinates ``u`` (N, 3) -> (N, 5), trilinearly.

    **Interpolated, and the first version of this was not, which broke it.** A 32-cell grid
    over the canonical box is about 5 mm a cell along the spine and 11 mm laterally, while
    the candidates in one fan sit roughly 9 mm apart -- so nearest-cell lookup returns the
    *same* prior for most of a fan, every candidate scores identically, and a ranking metric
    has nothing to rank. Smoothing does lose the claim that a value is the atlas's own
    estimate at that point; it does not lose the *ordering*, and ordering is the entire
    question here.
    """
    prior = np.asarray(prior)
    grid = np.asarray(prior.shape[1:])
    # Cell centres sit at (i + 0.5) / n, so the continuous index is u * n - 0.5.
    pos = np.clip(np.asarray(u, dtype=float) * grid - 0.5, 0, grid - 1)
    lo = np.floor(pos).astype(int)
    hi = np.minimum(lo + 1, grid - 1)
    frac = pos - lo
    out = np.zeros((len(pos), prior.shape[0]))
    for corner in range(8):
        bits = ((corner >> 0) & 1, (corner >> 1) & 1, (corner >> 2) & 1)
        idx = [np.where(b, hi[:, k], lo[:, k]) for k, b in enumerate(bits)]
        w = np.prod([frac[:, k] if b else 1.0 - frac[:, k]
                     for k, b in enumerate(bits)], axis=0)
        out += w[:, None] * prior[:, idx[0], idx[1], idx[2]].T
    return out


def normalise(x: np.ndarray, floor: float = 1e-6) -> np.ndarray:
    """Rows to categorical distributions, with a floor.

    The floor is the practical point of probabilistic-atlas tissue classification: a hard zero from either approximate source
    would rule a level out permanently, and neither source is reliable enough to do that.
    """
    x = np.maximum(np.asarray(x, dtype=np.float64), floor)
    return x / x.sum(axis=1, keepdims=True)


def bayesian_fusion(evidence: np.ndarray, prior: np.ndarray) -> np.ndarray:
    """``posterior = evidence * prior / Z``, rows independently -- as in probabilistic-atlas tissue classification (IEEE TMI 1999)."""
    return normalise(normalise(evidence) * normalise(prior))


# --------------------------------------------------------------- level evidence ----

def oracle_level_evidence(prior: np.ndarray, u_true: np.ndarray,
                          sharpness: float = 1.0) -> np.ndarray:
    """The level evidence a *perfect* frame classifier would supply.

    Taken as the atlas prior at the frame's **true** coordinate, which is the level
    composition actually in view there. This is privileged -- it uses the held-out
    patient's geometry -- and exists to establish the ceiling of the fusion before a real
    classifier is trained, exactly as the reference implementation's default does with the
    simulator's own label slice.
    """
    p = atlas_lookup(prior, u_true)
    return normalise(p ** sharpness)


# ------------------------------------------------------------------- methods ----

def method_costs(name: str, ctx: dict, rows: np.ndarray) -> np.ndarray:
    """One candidate set scored by one integration. Lower is better, always."""
    if name == "coord":
        d = (ctx["u_pred"][rows] - ctx["mu"]) * ctx["scale"]
        return np.linalg.norm(d, axis=1)
    if name == "maha":
        d = ctx["u_pred"][rows] - ctx["mu"]
        return np.sqrt(np.maximum(np.einsum("ni,ij,nj->n", d, ctx["precision"], d), 0.0))
    if name.startswith("bayes"):
        # `bayes/<pose>_<evidence>`: which half of the composition is given, and which is
        # read from the frame. The deployable corner is learned/learned.
        _, spec = name.split("/")
        pose_src, ev_src = spec.split("_")
        u_pose = ctx["u_true"] if pose_src == "oracle" else ctx["u_pred"]
        prior = atlas_lookup(ctx["prior"], u_pose[rows])
        if ev_src == "oracle":
            evidence = oracle_level_evidence(ctx["prior"], ctx["u_true"][rows])
        elif ev_src == "uniform":
            # The ablation that says how much of `bayes` is the prior alone: with no
            # information from the frame, the posterior *is* the prior.
            evidence = np.full_like(prior, 1.0 / len(LUMBAR))
        else:
            raise SystemExit(f"no evidence source {ev_src!r}")
        return -bayesian_fusion(evidence, prior)[:, TARGET_INDEX]
    if name == "retrieval":
        # E_p[ d(u, mu) ] over the posterior on bank rows, not d(E_p[u], mu). A posterior
        # split between L3 and L5 has its mean on L4 and would score as arrived; the
        # expectation of the distance says it is one level away either way.
        u = ctx["bank_u"][ctx["retr_index"][rows]]                        # (n, k, 3)
        d = np.linalg.norm((u - ctx["mu"]) * ctx["scale"], axis=2)        # (n, k)
        return (ctx["retr_w"][rows] * d).sum(axis=1)
    if name.startswith("retrieval@pred/"):
        # R3: the same expectation, over the neighbours of the *imagined* successor. Per
        # candidate, like the M3 rows, because the latent depends on the action.
        idx, w = ctx["retr_pred"][name.split("/", 1)[1]]
        u = ctx["bank_u"][idx]
        d = np.linalg.norm((u - ctx["mu"]) * ctx["scale"], axis=2)
        return (w * d).sum(axis=1)
    if name == "retrieval@mean":
        # The collapsed version, kept as a row so the difference the expectation makes is
        # a number in the table rather than an argument.
        d = (ctx["u_retr"][rows] - ctx["mu"]) * ctx["scale"]
        return np.linalg.norm(d, axis=1)
    if name == "oracle_coord":
        d = (ctx["u_true"][rows] - ctx["mu"]) * ctx["scale"]
        return np.linalg.norm(d, axis=1)
    if name in ctx.get("m3_u", {}):
        # Already per-candidate: M3's coordinate depends on the *action*, not only on the
        # frame, so it is computed fan by fan and indexed by candidate rather than by the
        # shard row every frozen-head method uses.
        d = (ctx["m3_u"][name] - ctx["mu"]) * ctx["scale"]
        return np.linalg.norm(d, axis=1)
    raise SystemExit(f"no method {name!r}")


#: What `load_checkpoint` can return. Each `wrong_` variant is the same architecture and
#: the same budget as the arm it shadows, trained against permuted coordinates.
ARMS = ("baseline", "aux_coord", "control", "input", "input+aux_coord",
        "wrong_aux_coord", "wrong_control", "wrong_input", "wrong_input+aux_coord")


def load_checkpoint(path: Path, device: str, frame_kind: str):
    """A predictor checkpoint as ``(arm, tag, model, action stats, fitted_on)``.

    The arm is read off what the checkpoint *records* -- its coordinate head, whether the
    head's gradient was detached, whether the proprio slot carries a coordinate -- and never
    off the filename, so a mislabelled file cannot turn the control into the method in a
    table. Three ways a checkpoint can be wrong are refused rather than absorbed, because
    each produces numbers instead of an error: a head or an input that speaks a different
    canonical frame from the atlas target (the same three floats name a different place),
    and a checkpoint with no record of the subjects it was trained on (then "scored on
    unseen patients" is an assertion nobody can check).
    """
    blob = torch.load(path, map_location=device, weights_only=False)
    config = blob["config"]
    has_head = bool(config.get("coord_dim"))
    has_input = config.get("proprio_dim", 1) == 3
    # The wrong-atlas control is the one arm the *config* cannot tell apart from the
    # method: same head, same lambda, same proprio slot, same tensor shapes. Only the
    # training run knows its targets were permuted, so it records it, and the row is
    # named for it here -- otherwise the control would appear in the table as the method,
    # which is precisely the mislabelling this function refuses everywhere else.
    wrong = bool(blob.get("shuffle_coords"))
    if wrong and not (has_head or has_input):
        raise SystemExit(f"{path} records shuffled coordinates but has no atlas anywhere")
    prefix = "wrong_" if wrong else ""
    if has_head and config.get("coord_detach"):
        arm = prefix + "control"
    elif has_head and has_input:
        arm = prefix + "input+aux_coord"
    elif has_head:
        arm = prefix + "aux_coord"
    elif has_input:
        arm = prefix + "input"
    else:
        arm = "baseline"
    if (has_head or has_input) and blob.get("coord_frame") != frame_kind:
        raise SystemExit(
            f"{path} speaks coordinates in {blob.get('coord_frame')!r} but the atlas "
            f"target is in {frame_kind!r}; the two are not interchangeable.")
    model = LatentWorldModel(**config).to(device)
    load_weights(model, blob["state_dict"])
    model.eval()
    fitted_on = blob.get("fitted_on")
    if fitted_on is None:
        raise SystemExit(
            f"{path} does not record which subjects it was trained on, so it cannot be "
            "shown not to have seen the ones it is about to be scored on. Retrain with a "
            "version of train_world_model.py that writes `fitted_on`.")
    return arm, f"{arm}/{path.stem}", model, ActionStats.from_dict(blob["action_stats"]), fitted_on


def load_m3(path: Path, device: str, frame_kind: str):
    """`load_checkpoint` restricted to the arms that carry their own coordinate head."""
    arm, tag, model, stats, fitted_on = load_checkpoint(path, device, frame_kind)
    if model.coord_head is None:
        raise SystemExit(
            f"{path} has no coordinate head (arm {arm!r}). It is not an auxiliary-loss "
            "checkpoint; train it with --aux-coord.")
    return tag, model, stats, fitted_on


def same_population(seen: tuple | None, name: str, fitted_on: list) -> tuple:
    """Fold one arm's training subjects into the set the arms so far agree on.

    Arms that are meant to differ in one thing must not differ in their population, and
    this is not a hypothetical: the full-frame latent cache was still being built while
    these arms were being submitted, so a job started ten minutes later would have trained
    on more patients -- silently, with nothing in either output to show it. The checkpoints
    record their own subjects, so the invariant is checkable at the point where the two
    numbers are about to be put in one table.
    """
    subjects = sorted(fitted_on)
    if seen is None:
        return subjects, name
    if subjects != seen[0]:
        raise SystemExit(
            f"{name} was trained on {len(subjects)} subjects and {seen[1]} on "
            f"{len(seen[0])}, and the sets differ. These arms are not a controlled "
            "comparison -- retrain them on one population (train_world_model.py "
            "--patients-file).")
    return seen


@torch.no_grad()
def imagine(model, stats, z_anchor: torch.Tensor, actions: np.ndarray, device: str, *,
            proprio: np.ndarray | None = None) -> torch.Tensor:
    """``(K, P, D)`` predicted successor latents of a fan's K candidates from one anchor.

    The window construction is `rank_actions.py`'s and is duplicated deliberately rather
    than shared: the second frame is a placeholder for the window's second slot, the
    prediction is read from the first, and a helper that hid that would make it easy to
    later feed the *real* successor in and leak the answer. ``proprio`` is the anchor's
    coordinate for the atlas-as-input arm, ``(3,)``, held across the window as training did.
    """
    k = len(actions)
    action = torch.from_numpy(stats.normalize(actions)).to(device)[:, None].expand(-1, 2, -1)
    window = model._norm(z_anchor)[None, None].expand(k, 2, -1, -1)
    p = None
    if proprio is not None:
        p = torch.as_tensor(np.asarray(proprio, dtype=np.float32), device=device)
        p = p.reshape(1, 1, -1).expand(k, 2, -1)
    return model(window, action, proprio=p).predicted[:, -1]


@torch.no_grad()
def predicted_coordinates(model, stats, z_anchor: torch.Tensor, actions: np.ndarray,
                          device: str, *, head=None, rep: str | None = None,
                          proprio: np.ndarray | None = None) -> np.ndarray:
    """``(K, 3)`` canonical coordinates for a fan's K candidates, read from ``z_hat``.

    The coordinate comes from the checkpoint's own head when ``head`` is None, and from a
    frozen `PositionHead` on ``representation(z_hat, rep)`` otherwise -- the latter is how a
    checkpoint with no head of its own (the baseline, the atlas-as-input arm) gets a
    coordinate cost at all, and it is also what the closed loop's `atlas` policy does.

    ``proprio`` is the anchor's coordinate for the atlas-as-input arm, ``(3,)``, held across
    the window as training did.

    The window construction is `rank_actions.py`'s and is duplicated deliberately rather
    than shared: the second frame is a placeholder for the window's second slot, the
    prediction is read from the first, and a helper that hid that would make it easy to
    later feed the *real* successor in and leak the answer.
    """
    z_hat = imagine(model, stats, z_anchor, actions, device, proprio=proprio)
    if head is None:
        if model.coord_head is None:
            raise ValueError("this checkpoint has no coordinate head; pass a frozen one")
        return model.coord_head.predict(z_hat[:, None])[:, 0].cpu().numpy()
    from ..models.atlas_probe import representation
    return head.predict(representation(z_hat.cpu().numpy(), rep))


def m3_coordinates(model, stats, z_anchor, actions, device):
    """Kept for the tests and the older call sites: the own-head case of the above."""
    return predicted_coordinates(model, stats, z_anchor, actions, device)


# ------------------------------------------------------------------ the ladder ----

@dataclass(frozen=True)
class Integration:
    """One way of putting the atlas in, with everything a table needs to be read."""

    key: str            #: the argument a script passes, and the row label
    title: str          #: how it is named in the results
    summary: str        #: one line: what the cost actually is
    provenance: str     #: where the method comes from
    needs: tuple        #: what must exist at deployment
    trains: str         #: what choosing it costs
    deployable: bool    #: False for ceilings and for anything that reads held-out geometry


#: The registry, in the order a table should print them: ceiling first, then the learned
#: methods, then the floors. `scripts/atlas/` holds one entry point per key.
INTEGRATIONS = (
    Integration(
        key="oracle_coord", title="Oracle coordinate",
        summary="||s * (u_true - mu_L4)||: the true canonical coordinate against the "
                "population target. The ceiling every learned method is read against -- "
                "it removes the read-out entirely and leaves only the target and the cost.",
        provenance="ours (an upper bound, not a method)",
        needs=("atlas target", "the held-out patient's own geometry"),
        trains="nothing", deployable=False),
    Integration(
        key="coord", title="atlas as the goal: a point target",
        summary="||s * (u_hat - mu_L4)||, the read-out coordinate against the training "
                "population's mean L4 standard-view pose, weighted into millimetres by the "
                "population mean canonical-to-mm scale.",
        provenance="ours",
        needs=("a fitted position head", "atlas target"),
        trains="nothing (the head is already fitted)", deployable=True),
    Integration(
        key="maha", title="atlas as the goal: a target distribution",
        summary="sqrt((u_hat - mu)^T Sigma_L4^-1 (u_hat - mu)): how many target "
                "uncertainties away rather than how many millimetres, which is what a "
                "*probabilistic* atlas says rather than a mean.",
        provenance="ours",
        needs=("a fitted position head", "atlas target with covariance"),
        trains="nothing", deployable=True),
    Integration(
        key="bayes", title="atlas as a prior: level posterior by Bayesian fusion",
        summary="posterior(level) = image_evidence(level) * atlas_prior(level) / Z, cost "
                "= -posterior(L4). Never regresses a coordinate, so it does not inherit "
                "the single-frame read-out limit -- a five-way level decision is a coarser "
                "question than a 9 mm displacement.",
        provenance="'Automated Model-Based Tissue Classification of MR Images of the "
                   "Brain', IEEE TMI 18(10):897-908, 1999, doi:10.1109/42.811270 -- there `MR intensity evidence x tissue "
                   "spatial prior -> tissue posterior`, here `US evidence x lumbar spatial "
                   "prior -> L1..L5 posterior`. The task framing (2D US placed into a 3D "
                   "anatomical atlas, then used for guidance) follows Pose-GuideNet "
                   "(MICCAI 2024, arXiv:2408.09931), which does "
                   "not do this per-level multiplication.",
        needs=("the atlas grid", "a pose to look the prior up with",
               "a five-way level evidence from the frame"),
        trains="nothing (scored on a ladder of given/learned halves)", deployable=True),
    Integration(
        key="aux_coord", title="atlas in the training loss: auxiliary coordinate",
        summary="L = L_latent + lambda * ||g(z_hat_{t+1}) - u_{t+1}||^2, with the "
                "coordinate head g trained *jointly*, so the gradient reaches the "
                "predictor and the representation the planner ranks with is the one being "
                "shaped. The cost is then M1a's, with the coordinate from a different "
                "source. The only integration that changes the representation rather than "
                "reading from a frozen one.",
        provenance="ours. Precedent for adding an auxiliary spatial prediction to a "
                   "navigation objective: 'Learning to Navigate in "
                   "Complex Environments', ICLR 2017, arXiv:1611.03673 (auxiliary depth "
                   "prediction and loop-closure classification on the shared "
                   "representation); 'Reinforcement Learning with "
                   "Unsupervised Auxiliary Tasks', ICLR 2017, arXiv:1611.05397. The "
                   "nearest ultrasound precedent is arXiv:2507.18424 (2025), which "
                   "attaches an auxiliary head to a V-JEPA "
                   "*predictor's* patch embeddings -- the same place this one attaches -- "
                   "and combines it as lambda*L_jepa + (1-lambda)*L_ll with lambda 0.25. "
                   "That head regresses the *relative* offset between two patches of one "
                   "clip: a self-supervised locality regulariser with no anatomy in it, "
                   "evaluated on segmentation. Ours regresses an *absolute* coordinate in "
                   "the cross-patient canonical frame the population atlas defines, and "
                   "that coordinate is the planner's cost rather than a regulariser. "
                   "That work's weight ratio (1-lambda)/lambda = 3 is why the lambda sweep here "
                   "reaches 3.0. DINO-WM (arXiv:2411.04983) deliberately does none of "
                   "this: its claim is that task-agnostic pre-trained features suffice, "
                   "so M3 is a departure from the baseline recipe and is reported as one.",
        needs=("a checkpoint trained with --aux-coord", "atlas target"),
        trains="**the predictor** -- one training run per arm, plus its detached control",
        deployable=True),
    Integration(
        key="input", title="atlas as an input to the predictor",
        summary="The frame's canonical coordinate goes into the predictor's proprio slot, "
                "held across the window, so the *dynamics* model knows roughly where in "
                "the anatomy it is. Changes what the predictor sees, not the cost: the "
                "cost is M1a's, with a frozen head reading z_hat. Scored on a ladder -- "
                "`@oracle_u` feeds the true coordinate (what anatomical context is worth "
                "if you had it), `@learned_u` feeds the localiser's (deployable).",
        provenance="'Autonomous Path Planning for Intercostal Robotic Ultrasound "
                   "Imaging Using Reinforcement Learning' "
                   "(arXiv:2404.09927, 2024) uses a CT atlas as the RL *state*, arguing it "
                   "turns the POMDP fully observable -- with the patient's own CT and a "
                   "registration. Here the same slot is fed the population-frame "
                   "coordinate a localiser produces from the image alone, which is what "
                   "makes it deployable and also what makes it inherit the localiser's "
                   "error. Training feeds the true coordinate (teacher forcing), as that "
                   "work feeds the registered atlas.",
        needs=("a checkpoint trained with --input-coord",
               "a fitted position head -- for the input at test time and for the cost"),
        trains="**the predictor** -- one training run, scored twice", deployable=True),
    Integration(
        key="retrieval", title="atlas as a retrieval index: nearest neighbours in a metric space",
        summary="A metric head maps the frame into a space where Euclidean distance is "
                "anatomical millimetres, and the k nearest *indexed training frames* with "
                "inverse-distance weights are the frame's posterior over positions -- a "
                "local weighted combination of training coordinates, no parametric "
                "regression. The cost is the expectation of M1a's distance under that "
                "posterior (`retrieval@mean` is the cost of its mean, kept to show the "
                "difference), so the row differs from `coord` in where the coordinate came "
                "from and in nothing else. It is the one read-out on the frozen "
                "representation that does not regress, which is why it can still separate "
                "`the representation does not carry position` from `a regression is the "
                "wrong read-out`.",
        provenance="AdLocUI (MICCAI 2022, arXiv:2209.05477) for 2D-into-3D "
                   "localisation -- supervised pretraining, then unsupervised adaptation "
                   "by cycle consistency, so not a purely supervised method -- and "
                   "arXiv:2412.07741 for "
                   "putting probe location into a contrastive objective for ultrasound "
                   "retrieval.",
        needs=("a metric embedding head", "an indexed training set"),
        trains="a metric head and its index (not the predictor)", deployable=True),
)

BY_KEY = {i.key: i for i in INTEGRATIONS}


def rows_for(keys) -> tuple:
    """Expand method keys into the row labels a scoreboard uses.

    `bayes` is one *method* and four rows, because which half of the composition is given
    and which is read from the frame changes what the number means; collapsing them would
    report an oracle as a result.
    """
    out = []
    for key in keys:
        if key == "bayes":
            out += ["bayes/oracle_oracle", "bayes/oracle_uniform",
                    "bayes/learned_oracle", "bayes/learned_uniform"]
        elif key in ("aux_coord", "input"):
            continue                    # their rows are named after the checkpoints
        elif key == "retrieval":
            out += ["retrieval", "retrieval@mean"]
        else:
            out.append(key)
    return tuple(out)

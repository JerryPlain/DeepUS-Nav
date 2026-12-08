"""One candidate set, one cost, one verdict: the layer every ranking experiment shares.

Version 4 asks the same question of four different things -- an image-goal distance, a
learned value head, a localiser's coordinate, an atlas belief -- and the answers only mean
something next to each other if they were measured on *the same fans with the same
metric*. That is easy to say and easy to lose: `rank_actions.py` grew its own fan loop,
the position probe grew another, and a main table assembled from two loops that disagree
about which candidate sets they scored is a table of incomparable numbers.

So the fan iteration, the metric and the aggregation live here once, and an experiment
supplies only the part that is actually its own: a function from candidates to cost.

**What a fan is.** The counterfactual branches: one anchor state, K actions applied to it
from that same state, and for each the frame that actually resulted. They were generated
for this question, which is why a one-step ranking costs no new simulation.

**Three scales, and only one of them is the task.** A cost can correlate with the truth
because it knows roughly where in the body it is (*between* fans) while being blind to
which of eight candidate actions is best (*within* a fan). A planner asks the second
question, thousands of times, and a global correlation reported alone hides the
difference -- :func:`summarise` therefore reports both and never pools them into one
number.

**Patients are the sampling unit.** `main` offers 2 000 fans per patient, so a standard
error computed over fans shrinks with a quantity that is mostly repetition of the same
anatomy. Forty patients is the sample; the bootstrap here resamples patients.
"""
from __future__ import annotations

from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

import torch
from torch import nn

from .envs import TransitionBatch

#: SonoGym's own weighting between position and angle in the navigation reward. The two
#: are kept apart on disk precisely so this can be changed; it is named here so that every
#: experiment changes it in one place or not at all.
W_POS = 0.03


@dataclass(frozen=True)
class Fan:
    """K counterfactual actions from one anchor state, and what each actually achieved.

    ``truth`` is the task's own potential after the step, so lower is better and the
    ranking question is "does the cost order these the way the environment does".
    ``anchor`` and ``next_index`` are *shard frame numbers*, which is what a latent cache
    is keyed by -- never row numbers, which differ between a full and a subsampled cache.
    """

    patient: str
    anchor: int
    next_index: np.ndarray
    actions: np.ndarray
    truth: np.ndarray
    edges: np.ndarray

    def __len__(self) -> int:
        return len(self.truth)


def true_cost(batch: TransitionBatch, edges: np.ndarray, w_pos: float = W_POS) -> np.ndarray:
    """What each action actually achieved: the task's own potential, after the step.

    Ranking on position alone would call an action that slid sideways while fixing the
    rotation a failure, which the task's own reward does not.
    """
    return w_pos * batch.next_pos_error_mm[edges] + batch.next_angle_error_rad[edges]


def iter_shards(transitions: Path | str, *, only: Sequence[str] | None = None,
                available: Sequence[str] | None = None, max_fans: int = 0,
                min_k: int = 2, w_pos: float = W_POS,
                ) -> Iterator[tuple[str, TransitionBatch, list[Fan]]]:
    """Walk a split's shards, yielding ``(patient, batch, fans)``.

    ``only`` is the subject set the experiment declares -- an id it names but the split
    does not have is an error, because a quietly smaller evaluation set is the failure
    this signature exists to prevent. ``available`` is the weaker filter: what a cache
    happens to hold. The two are separate arguments on purpose, so "I asked for forty
    patients and got thirty-five" is visible to the caller rather than absorbed.

    ``max_fans`` is spread evenly over patients rather than taken as a prefix, so capping
    thins each patient's share and keeps the split's whole population.
    """
    transitions = Path(transitions)
    shards = sorted(transitions.glob("*.npz"))
    if only is not None:
        wanted = set(only)
        missing = wanted - {q.stem for q in shards}
        if missing:
            raise FileNotFoundError(
                f"{transitions} has no shard for {len(missing)} requested patients: "
                f"{' '.join(sorted(missing))}")
        shards = [q for q in shards if q.stem in wanted]
    if available is not None:
        shards = [q for q in shards if q.stem in set(available)]
    per_patient = max(1, max_fans // max(1, len(shards))) if max_fans else 0

    for shard in shards:
        batch = TransitionBatch.load(shard, with_images=False)
        groups = batch.groups()
        if per_patient:
            groups = groups[:per_patient]
        fans = [Fan(patient=shard.stem,
                    anchor=int(batch.anchor_index[edges[0]]),
                    next_index=np.asarray(batch.next_index[edges]),
                    actions=np.asarray(batch.actions[edges]),
                    truth=true_cost(batch, edges, w_pos),
                    edges=np.asarray(edges))
                for edges in groups if len(edges) >= min_k]
        if fans:
            yield shard.stem, batch, fans


# --------------------------------------------------------------------------- metrics

def _pearson(a: np.ndarray, b: np.ndarray) -> float:
    """Pearson r, or NaN when either side is constant.

    A fan whose eight candidates all achieved the same thing, or a cost that scored them
    all identically, carries no evidence about ordering. NaN propagates that into
    ``nanmean`` rather than a zero, which would be read as "measured, and uncorrelated".
    """
    a, b = np.asarray(a, float), np.asarray(b, float)
    a, b = a - a.mean(), b - b.mean()
    denominator = np.sqrt((a * a).sum() * (b * b).sum())
    return float((a * b).sum() / denominator) if denominator > 0 else float("nan")


def _rank(x: np.ndarray) -> np.ndarray:
    """Average ranks, so that ties do not manufacture an ordering."""
    x = np.asarray(x, float)
    order = np.argsort(x, kind="stable")
    ranks = np.empty(len(x), float)
    ranks[order] = np.arange(len(x), dtype=float)
    # average the ranks inside each run of equal values
    for value in np.unique(x):
        tied = x == value
        if tied.sum() > 1:
            ranks[tied] = ranks[tied].mean()
    return ranks


def rank_metrics(cost: np.ndarray, truth: np.ndarray) -> dict:
    """top-1, pairwise AUC, regret and within-fan correlation for one candidate set.

    **The first two follow "Is Your LLM Secretly a World Model of the Internet?"
    (arXiv:2411.06559), Appendix D.2**, which scores a world model offline by
    how it ranks actions *within one state*: their *pair-wise accuracy* counts a
    (ground-truth, deviation) pair correct when the ground truth scores at least as well,
    and their *state-level accuracy* requires the ground truth to beat every deviation in
    that state. `auc` and `top1` below are those two quantities.

    Where this differs, and it is a strengthening rather than a variation: their deviations
    are candidate elements chosen by a ranking model and labelled by an LLM judge, so
    "correct" is one annotated action against unlabelled alternatives. A counterfactual fan
    gives every candidate its own *rendered* successor and its own measured cost, so there
    is a full ordering to be right or wrong about rather than one right answer -- which is
    why `auc` is over all ordered pairs and `regret` is available at all.

    Ties in the truth are dropped from the pairwise term rather than counted as wins: a
    pair the environment does not distinguish cannot be evidence about the model.

    ``r`` and ``rho`` are the *within-fan* correlations -- the quantity a planner's
    decision actually rests on, and the one a global correlation is most able to flatter.
    """
    cost, truth = np.asarray(cost, float), np.asarray(truth, float)
    chosen, best = int(np.argmin(cost)), int(np.argmin(truth))
    better = truth[:, None] < truth[None, :]           # i genuinely better than j
    ranked = cost[:, None] < cost[None, :]             # the cost says so too
    # A tie in the *cost* counts a half, which is the Mann-Whitney definition and the
    # only one that puts an uninformative cost at 0.5. Strict `<` scores both directions
    # of a tie as wrong, so a cost that separates nothing lands at 0.0 -- indistinguishable
    # from one that is perfectly backwards. Continuous costs almost never tie, which is why
    # this went unnoticed until an atlas lookup on a discrete grid produced fans whose eight
    # candidates all scored identically. (arXiv:2411.06559 counts a tie as
    # *correct*; a half is the neutral choice and is what "AUC" means elsewhere.)
    level = (cost[:, None] == cost[None, :])
    pairs = int(better.sum())
    return {
        "top1": float(truth[chosen] == truth[best]),
        "auc": float(((better & ranked).sum() + 0.5 * (better & level).sum()) / pairs)
        if pairs else float("nan"),
        "regret": float(truth[chosen] - truth[best]),
        "r": _pearson(cost, truth),
        "rho": _pearson(_rank(cost), _rank(truth)),
        "cost_mean": float(cost.mean()),
        "truth_mean": float(truth.mean()),
        "k": len(cost),
    }


class Scoreboard:
    """Per-fan rows for several costs measured on the *same* fans, and their summary.

    Every cost is added under a name and carries the patient it came from, which is what
    makes the patient-level bootstrap and the per-patient breakdown possible after the
    fact. Costs added here are guaranteed comparable because they were handed the same
    :class:`Fan`; that guarantee is the reason this is a class and not a loose list.
    """

    def __init__(self) -> None:
        self.rows: dict[str, list[dict]] = {}

    def add(self, name: str, fan: Fan, cost: np.ndarray) -> dict:
        row = rank_metrics(cost, fan.truth)
        row["patient"] = fan.patient
        self.rows.setdefault(name, []).append(row)
        return row

    def names(self) -> list[str]:
        return list(self.rows)

    def summarise(self, name: str, *, n_boot: int = 1000, seed: int = 0) -> dict:
        return summarise(self.rows[name], n_boot=n_boot, seed=seed)

    def table(self, **kwargs) -> dict[str, dict]:
        return {name: self.summarise(name, **kwargs) for name in self.rows}


_COLUMNS = ("top1", "auc", "regret", "r", "rho", "cost_mean", "truth_mean", "k")


def _columns(rows: Sequence[dict]) -> dict[str, np.ndarray]:
    """Rows of dicts into columns of floats, once, so the bootstrap can index them.

    A thousand resamples of eighty thousand fans rebuilds every column a thousand times if
    the statistic is written against dicts. Here the columns are built once and a resample
    is an index array, which is what makes the patient-level interval affordable at `main`
    scale rather than something quietly dropped from the report.
    """
    return {key: np.array([r[key] for r in rows], float) for key in _COLUMNS}


def _nanmean(x: np.ndarray) -> float:
    """``nanmean`` that reads an all-NaN column as "no evidence" instead of warning.

    An all-NaN within-fan correlation is not a degenerate case to be warned about: it is
    the exact signature of a cost that scores every candidate in a fan identically, which
    is a result the report has to be able to state.
    """
    ok = ~np.isnan(x)
    return float(x[ok].mean()) if ok.any() else float("nan")


def _statistics(col: dict[str, np.ndarray], take: np.ndarray | None = None) -> dict:
    """The point estimates, over all rows or over the resampled subset ``take``."""
    c = col if take is None else {k: v[take] for k, v in col.items()}
    chance = float((1.0 / c["k"]).mean())
    top1 = float(c["top1"].mean())
    return {
        "top1": top1,
        "top1_excess": top1 - chance,
        "auc": _nanmean(c["auc"]),
        "regret": float(c["regret"].mean()),
        "r_within": _nanmean(c["r"]),
        "rho_within": _nanmean(c["rho"]),
        # Between fans: one point per candidate set. This is the scale that answers "am I
        # roughly in the right region", and it is *not* the planner's question.
        "r_between": _pearson(c["cost_mean"], c["truth_mean"]),
    }


def summarise(rows: Sequence[dict], *, n_boot: int = 1000, seed: int = 0) -> dict:
    """Point estimates plus a patient-level bootstrap CI for each.

    Resampling patients rather than fans is the whole point. Two thousand fans from one
    patient are two thousand looks at one anatomy, and an interval computed over them
    describes how well the number is pinned down *for that patient*, not how it would
    move on the next one. The claim is cross-patient, so the resampling unit is a patient.
    """
    rows = list(rows)
    if not rows:
        return {"fans": 0, "patients": 0}
    col = _columns(rows)
    point = _statistics(col)

    where: dict[str, list[int]] = {}
    for i, row in enumerate(rows):
        where.setdefault(row["patient"], []).append(i)
    patients = sorted(where)
    index = [np.array(where[p]) for p in patients]

    rng = np.random.default_rng(seed)
    draws = {key: np.empty(n_boot) for key in point}
    for b in range(n_boot):
        take = np.concatenate([index[i] for i in
                               rng.integers(0, len(patients), len(patients))])
        for key, value in _statistics(col, take).items():
            draws[key][b] = value
    with np.errstate(invalid="ignore"):
        ci = {f"{key}_ci": [float(np.nanpercentile(v, 2.5)) if np.isfinite(v).any()
                            else float("nan"),
                            float(np.nanpercentile(v, 97.5)) if np.isfinite(v).any()
                            else float("nan")] for key, v in draws.items()}

    return {"fans": len(rows), "patients": len(patients),
            "chance_top1": float((1.0 / col["k"]).mean()), **point, **ci,
            # Per patient, so "the gain came from three patients" is visible rather than
            # averaged away. Version 4's gate into closed loop asks for exactly this.
            "by_patient": {p: _statistics(col, np.array(where[p])) for p in patients}}


#: Below this many held-out patients a patient-level percentile bootstrap has nothing to
#: resample. With two patients there are three distinct resamples in total, so the
#: interval it reports is an artefact of that arithmetic rather than a measurement -- and
#: it comes out *narrow*, which reads as confidence. `debug` has two validation patients,
#: which is exactly the situation this guard exists for.
MIN_PATIENTS_FOR_CI = 5


def reliable(summary: dict) -> bool:
    """Is there enough of a patient sample for the interval to mean anything?"""
    return summary.get("patients", 0) >= MIN_PATIENTS_FOR_CI


def beats_chance(summary: dict, key: str = "top1_excess") -> bool:
    """Does the 95 % patient-level interval sit entirely above zero?

    The gate every Version 4 stage is written against, in one place so that "significant"
    means the same thing in all of them. Only defined for the keys whose null value *is*
    zero -- ``top1_excess`` and the correlations. ``auc`` (null 0.5) and ``regret`` (null
    is whatever chance achieves) have to be compared against a control arm scored on the
    same fans, not against a constant, so they are refused here rather than given a
    plausible-looking answer.
    """
    if not (key.endswith("_excess") or key.startswith("r_") or key.startswith("rho_")):
        raise ValueError(
            f"{key!r} has no fixed null value; compare it against a control arm scored "
            "on the same fans instead")
    if not reliable(summary):
        raise ValueError(
            f"{summary.get('patients', 0)} patients is below the {MIN_PATIENTS_FOR_CI} a "
            "patient-level bootstrap needs; this interval is arithmetic, not evidence. "
            "Score more patients rather than reading it.")
    low, _ = summary[f"{key}_ci"]
    return low > 0


# ------------------------------------------------------------ latent readouts ----
#
# Four ways to turn "how far is this candidate from the goal" into a number, from the same
# latents. The baseline `l2` is what both published world-model baselines plan with; the
# other three each remove one thing that could be drowning the pose signal.

def _flat(z):
    """``(K, P, D)`` patch tokens -> ``(K, P*D)``; already-flat input passes through."""
    return z.reshape(z.shape[0], -1) if z.ndim > 2 else z


def readout(name: str, z_cand, z_goal, z_now=None):
    """One fan's candidates scored against a goal latent. Lower is better, always.

    ``l2``
        ``||z_k - z_goal||``. The published cost. Carries every difference between the two
        images, of which pose is one and this episode's appearance draw is another.
    ``cosine``
        Direction only. If the nuisance is dominated by overall gain or brightness -- a
        change in the *magnitude* of the representation -- dropping the norm removes it.
    ``centroid``
        ``||z_k - mean_j z_j||``, and **deliberately goal-free**. This is what the obvious
        "subtract the candidate set's mean, the way `k_way_action_matching` does" recipe
        actually collapses to here: with one goal rather than K targets, subtracting the
        fan mean from every difference leaves ``z_k - z̄``, in which ``z_goal`` has
        cancelled exactly. Kept as a *control*, not as a candidate cost -- if it scores
        as well as a goal-directed readout, that readout was not using the goal either.
    ``progress``
        The appearance-cancelling one. All K candidates and the anchor share this
        episode's appearance draw, so the displacement ``z_k - z_now`` is very nearly free
        of it, while ``z_k - z_goal`` is not: the goal is rendered with randomisation off
        and no frame can match it. Scoring the displacement's component along the
        direction to the goal keeps the nuisance to a single fixed direction shared by all
        K, instead of a per-candidate cross term. Needs the anchor latent.
    """
    z_cand, z_goal = _flat(z_cand), z_goal.reshape(-1)
    if name == "l2":
        return (z_cand - z_goal).norm(dim=1)
    if name == "cosine":
        a = z_cand / z_cand.norm(dim=1, keepdim=True).clamp_min(1e-8)
        b = z_goal / z_goal.norm().clamp_min(1e-8)
        return 1.0 - a @ b
    if name == "centroid":
        return (z_cand - z_cand.mean(0, keepdim=True)).norm(dim=1)
    if name == "progress":
        if z_now is None:
            raise ValueError("the 'progress' readout needs the anchor latent")
        direction = z_goal - _flat(z_now.reshape(1, -1))[0]
        direction = direction / direction.norm().clamp_min(1e-8)
        # negated so that "moved further along the direction to the goal" is a *lower*
        # cost, which is the convention every metric here assumes.
        return -((z_cand - _flat(z_now.reshape(1, -1))) @ direction)
    raise ValueError(f"unknown readout {name!r}; use one of {READOUTS}")


#: Order matters only for the printed table.
READOUTS = ("l2", "cosine", "centroid", "progress")


# ------------------------------------------------------------ training losses ----

def rank_loss(cost, truth, fan, temperature: float = 1.0):
    """RankNet over the pairs inside each fan, on costs standardised within the fan.

    Standardising first is not cosmetic. AUC does not change under a monotone rescaling of
    one fan's costs, so a loss that reacts to scale spends capacity on something the metric
    throws away -- and fans sit at wildly different distances from the target, which would
    otherwise dominate every gradient.
    """
    # group statistics without a Python loop over fans
    n = int(fan.max()) + 1
    count = torch.zeros(n, device=cost.device).index_add_(0, fan, torch.ones_like(cost))
    mean = torch.zeros(n, device=cost.device).index_add_(0, fan, cost) / count.clamp_min(1)
    centred = cost - mean[fan]
    var = torch.zeros(n, device=cost.device).index_add_(0, fan, centred ** 2)
    # Clamped *before* the square root, not after. `sqrt` has an infinite derivative at
    # zero, and a fan whose candidates all get the same predicted cost has exactly zero
    # variance -- which happens in the first epochs, before the head has separated
    # anything. Clamping the output instead leaves the 0 * inf in the graph and the whole
    # run turns to NaN on the first such fan.
    z = centred / (var[fan] / count[fan].clamp_min(1)).clamp_min(1e-12).sqrt()

    same = fan[:, None] == fan[None, :]
    better = (truth[:, None] < truth[None, :]) & same       # i genuinely better than j
    if not better.any():
        return cost.sum() * 0.0
    diff = (z[:, None] - z[None, :])[better] / temperature  # want this negative
    return nn.functional.softplus(diff).mean()


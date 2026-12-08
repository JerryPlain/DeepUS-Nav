"""Who is trained on, who is held out, and the rule that keeps them apart.

**By subject, never by frame.** Raw-pixel retrieval localises a frame to 0.9 mm against a
gallery from its own subject and to 13.8 mm -- chance -- against another's. A frame-level
split leaks the held-out anatomy so completely that a model which learned nothing but
appearance memorisation would score near-perfectly. Everything below is a partition of
*subjects*.

Two schemes live here, and which one is right is decided by the size of the population.

**patient-holdout** (the default, and what the 417-subject population uses). A single
fixed train / val / test partition. The 95 % confidence interval on a mean over a held-out
set of :math:`n` subjects is :math:`1.96 \\sigma / \\sqrt{n}`, and the measured
between-subject spread is :math:`\\sigma = 3.1` mm::

    3 subjects   +/- 3.5 mm
    12 subjects  +/- 1.7 mm
    83 subjects  +/- 0.7 mm

At 83 test subjects (a 292 / 42 / 83 train / val / test split) the interval is well below
the ~2 mm effect this project is trying to detect, so one training run answers the question. Nothing is gained by resampling the
partition, and a fixed test set that is never touched until the end is the stronger claim.

**leave-one-patient-out** (what the twelve-subject SonoGym population needed). When the
whole population is twelve, no held-out set is large enough: a three-subject test set gives
+/- 3.5 mm, which cannot separate the methods. Leave-one-out uses every subject as an
unseen one exactly once and gets the interval down to +/- 1.7 mm, at the cost of twelve
trainings. That was the right trade at n = 12 and is the wrong one at n = 417 -- 417
trainings to *widen* the interval relative to a single holdout. Kept because the twelve
remain the population on which SonoGym's own baselines were measured, so any direct
comparison to their numbers has to run on their subjects under their constraints.

**The dev subset.** Decisions that are not hyper-parameters -- which renderer, whether the
atlas is used at all, the architecture family -- were made *before* any of this, on ``dev``.
Those subjects are forced into ``train``: a design decision made by looking at a subject is
a form of fitting to it, and a test set that contains one is contaminated no matter how
clean the training loop is. With 417 subjects that costs four training slots and buys a
test set with nothing on it.

**The atlas is a training-set object.** It is a population prior built from labels; built
over everyone it would carry held-out anatomy into the model. It is built from ``train``
only, and under leave-one-out rebuilt per fold.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

DEFAULT_PATH = Path("data/splits/full.json")

# Subjects used for pre-split design decisions: the renderer comparison, the
# observation-quality measurements, anything that fixed a default. Declared so the results
# can say which subjects informed the design, and pinned to `train` so none can reach test.
DEV_SUBJECTS = ["s0004", "s0006", "s0010", "s0015"]

# The subjects SonoGym released assets for, and therefore the only population on which our
# numbers and theirs are measured on the same anatomy.
SONOGYM_SUBJECTS = ["s0004", "s0006", "s0010", "s0012", "s0014", "s0015",
                    "s0024", "s0028", "s0029", "s0030", "s0034", "s0038"]

HOLDOUT = "patient-holdout"
LOO = "leave-one-patient-out"


@dataclass(frozen=True)
class Fold:
    """One outer fold: a held-out subject set and the rest.

    Under ``patient-holdout`` there is exactly one fold and ``val`` is the real validation
    set. Under leave-one-out there are as many folds as subjects and ``val`` is carved out
    of that fold's training subjects, so that hyper-parameters are never chosen with the
    held-out subject's influence in them.
    """

    index: int
    test: list[str]
    train: list[str]
    val: list[str]

    def inner(self) -> tuple[list[str], list[str]]:
        """``(train, val)`` for model selection inside this fold."""
        return list(self.train), list(self.val)


@dataclass(frozen=True)
class Split:
    scheme: str
    patients: list[str]
    folds: list[Fold]
    dev: list[str]

    def fold(self, i: int = 0) -> Fold:
        return self.folds[i]

    def subjects(self, which: str) -> list[str]:
        """``train`` / ``val`` / ``test`` / ``dev`` / ``all``.

        ``train``, ``val`` and ``test`` are only answerable when there is one partition.
        Under leave-one-out every subject is a test subject in some fold, so the question
        has no answer and is refused rather than given a plausible-looking default -- a
        silent one would be exactly the leak this module exists to prevent. Address folds
        by index there instead.
        """
        if which == "dev":
            return list(self.dev)
        if which == "all":
            return list(self.patients)
        if which in ("train", "val", "test"):
            if len(self.folds) != 1:
                raise ValueError(
                    f"{which!r} is not defined under {self.scheme}: there are "
                    f"{len(self.folds)} folds and every subject is held out in one of "
                    f"them. Use split.fold(i).{which} for a specific fold.")
            return list(getattr(self.folds[0], which))
        raise ValueError(f"unknown subject set {which!r}; "
                         "use 'train', 'val', 'test', 'dev' or 'all'")


def build(patients: list[str], dev: list[str] | None = None, *,
          scheme: str = HOLDOUT, test_frac: float = 0.2, val_frac: float = 0.1,
          seed: int = 0) -> Split:
    """Partition subjects. ``scheme`` is ``patient-holdout`` or ``leave-one-patient-out``.

    The holdout partition is a seeded permutation, not a slice of the sorted ids:
    TotalSegmentator ids run roughly in acquisition order, so taking the tail as the test
    set would confound the held-out set with whatever changed at the scanner over time.
    """
    import numpy as np

    pids = sorted(patients)
    dev = [p for p in (dev or DEV_SUBJECTS) if p in pids]

    if scheme == LOO:
        folds = []
        for i, p in enumerate(pids):
            rest = [q for q in pids if q != p]
            folds.append(Fold(index=i, test=[p], train=rest[:-2], val=rest[-2:]))
        return Split(scheme=LOO, patients=pids, folds=folds, dev=dev)

    if scheme != HOLDOUT:
        raise ValueError(f"unknown scheme {scheme!r}; use {HOLDOUT!r} or {LOO!r}")

    # `dev` is held out of the draw and appended to train afterwards, so its subjects
    # cannot land in val or test however the permutation falls.
    pool = [p for p in pids if p not in dev]
    order = np.random.default_rng(seed).permutation(len(pool))
    shuffled = [pool[i] for i in order]

    n_test = round(test_frac * len(pids))
    n_val = round(val_frac * len(pids))
    if n_test < 1 or n_val < 1 or n_test + n_val >= len(pool):
        raise ValueError(f"{len(pids)} subjects cannot be split "
                         f"{1 - test_frac - val_frac:.0%}/{val_frac:.0%}/{test_frac:.0%}")

    test = sorted(shuffled[:n_test])
    val = sorted(shuffled[n_test:n_test + n_val])
    train = sorted(shuffled[n_test + n_val:] + dev)
    return Split(scheme=HOLDOUT, patients=pids, dev=dev,
                 folds=[Fold(index=0, test=test, train=train, val=val)])


def digest(split: Split) -> str:
    """Identify the partition, and nothing else.

    Over the subject lists only -- not over the file, which also carries a timestamp and
    free-text notes. A digest that changed when the same split was rebuilt would be
    useless for the one thing it is for: telling whether two checkpoints saw the same
    subjects.
    """
    import hashlib

    canon = json.dumps({
        "scheme": split.scheme,
        "patients": split.patients,
        "dev": split.dev,
        "folds": [{"index": f.index, "test": f.test, "val": f.val, "train": f.train}
                  for f in split.folds],
    }, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canon.encode()).hexdigest()[:12]


def save(split: Split, path: Path | str = DEFAULT_PATH, **extra) -> str:
    """Write the split and return its digest, which belongs in every training config."""
    d = digest(split)
    payload = {
        "scheme": split.scheme,
        "digest": d,
        "n_patients": len(split.patients),
        "patients": split.patients,
        "dev": split.dev,
        "folds": [{"index": f.index, "test": f.test, "val": f.val, "train": f.train}
                  for f in split.folds],
        **extra,
    }
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(payload, indent=2) + "\n")
    return d


def load(path: Path | str = DEFAULT_PATH) -> Split:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(
            f"{p} not found -- run `python scripts/data/make_jepa_split.py` first. "
            "Nothing should guess a split: an eval that invents its own subject list is "
            "how test subjects end up in a design decision."
        )
    d = json.loads(p.read_text())
    return Split(scheme=d["scheme"], patients=d["patients"], dev=d["dev"],
                 folds=[Fold(index=f["index"], test=f["test"], train=f["train"],
                             # splits written before the population grew carved val out of
                             # train at use time rather than storing it
                             val=f.get("val", f["train"][-2:]))
                        for f in d["folds"]])


#: How many training subjects are set aside for method development. Forty because that is
#: what the position probe's patient-count sweep was measured against, and moving it would
#: make the 32.4 mm baseline incomparable to everything that follows it.
DEV_HOLDOUT_N = 40


def dev_holdout(split: Split, n: int = DEV_HOLDOUT_N) -> list[str]:
    """Training subjects reserved for choosing a method, in sorted order.

    **Why this is named here rather than recomputed by each caller.** `probe_position.py`
    derived it as "the last forty of the patients that happened to be in the latent
    cache". That is not a subject set, it is a side effect of which encoding jobs
    finished: seventeen `train` patients are missing from the world-model cache, so the
    same expression gives one answer against the probe cache and a different one against
    the world-model cache. Three consumers now need the *same* forty -- the probe that
    fits the head, the caching job that has to encode their frames, and the ranking that
    scores them -- and two of them cannot see the other's directory.

    **This is held out from the localiser, not from the predictor.** The world models are
    fitted on all 292 `train` subjects, so all forty of these are among them
    (`checkpoint["action_stats"]["fitted_on"]`). So a number measured here is honest about
    a head fitted on :func:`dev_pool`, and is *in-sample* for anything that runs the
    predictor. Predictor questions belong on `val`.
    """
    train = sorted(split.subjects("train"))
    if n > len(train):
        raise ValueError(f"asked for {n} held-out subjects from {len(train)} in train")
    return train[-n:]


def dev_pool(split: Split, n: int = DEV_HOLDOUT_N) -> list[str]:
    """The training subjects a development-stage model may be fitted on."""
    return sorted(split.subjects("train"))[:-n]

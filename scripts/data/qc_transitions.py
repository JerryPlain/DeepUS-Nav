"""Quality control for generated transition shards, before anything trains on them.

Every check here exists because a specific failure would otherwise surface late and
disguised -- as a world model that trains to a low latent loss and plans badly. They fall
into four groups:

``coverage``    the split is *complete*: every shard reported in, every patient present
``alignment``  the action on an edge really is the action that produced its second frame
``signal``     the change an action causes is above the speckle floor it competes with
``structure``   the graph is a graph: indices in range, chains contiguous, fans complete
``coverage``   the actions span their box, the anatomy is in view, the splits are disjoint

`alignment` is the one worth being paranoid about. A loader that is off by one still
trains, still reports a falling loss, and is only caught in closed loop -- so it is
checked here against the recorded commands rather than trusted.

Usage::

    python scripts/data/qc_transitions.py --mode debug
    python scripts/data/qc_transitions.py --root data/out/main/transitions --subjects train
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from deepusnav.envs import TransitionBatch
from deepusnav.modes import MODES, get_mode

SPLITS = ("train", "val", "test")


class Report:
    """Collects findings so one run prints every problem, not just the first."""

    def __init__(self) -> None:
        self.rows: list[tuple[str, str, str]] = []

    def add(self, level: str, group: str, message: str) -> None:
        self.rows.append((level, group, message))

    def ok(self, group, message): self.add("PASS", group, message)
    def warn(self, group, message): self.add("WARN", group, message)
    def fail(self, group, message): self.add("FAIL", group, message)

    def check(self, condition: bool, group: str, message: str) -> bool:
        (self.ok if condition else self.fail)(group, message)
        return bool(condition)

    @property
    def failed(self) -> int:
        return sum(1 for level, _, _ in self.rows if level == "FAIL")

    @property
    def warned(self) -> int:
        return sum(1 for level, _, _ in self.rows if level == "WARN")

    def render(self) -> str:
        mark = {"PASS": "  ok ", "WARN": "WARN ", "FAIL": "FAIL "}
        lines, group = [], None
        for level, this_group, message in self.rows:
            if this_group != group:
                group = this_group
                lines.append(f"\n{group}")
            lines.append(f"  {mark[level]} {message}")
        return "\n".join(lines)


def check_structure(b: TransitionBatch, pid: str, r: Report) -> None:
    n_frames = len(b.images)
    r.check(int(b.anchor_index.max(initial=-1)) < n_frames
            and int(b.next_index.max(initial=-1)) < n_frames,
            "structure", f"{pid}: every edge points inside images")

    covered = np.zeros(n_frames, bool)
    covered[b.anchor_index] = True
    covered[b.next_index] = True
    r.check(covered.all(), "structure",
            f"{pid}: no orphan frames ({int((~covered).sum())} uncovered)")

    try:
        episodes = b.episodes()
    except ValueError as exc:
        r.fail("structure", f"{pid}: episode chain broken -- {exc}")
        return
    r.check(all(len(e) for e in episodes), "structure",
            f"{pid}: {len(episodes)} contiguous episodes")

    fans = b.groups()
    degenerate = [g for g in fans if len(np.unique(b.actions[g], axis=0)) < 2]
    r.check(not degenerate, "structure",
            f"{pid}: all {len(fans)} branch fans hold at least two distinct actions")

    for name in ("frame_lumbar_fraction", "frame_target_fraction"):
        column = getattr(b, name)
        r.check(np.all(np.isfinite(column)), "structure",
                f"{pid}: {name} measured on every frame")


def check_alignment(b: TransitionBatch, pid: str, r: Report) -> None:
    """Is the action on an edge the action that produced its second frame?

    Two independent probes. The commands must move by exactly the clamped action, which
    catches a shuffled or shifted action column; and the image must move *with* the
    action, which catches a shuffled or shifted image column that the commands alone
    would not see.
    """
    executed = b.executed_actions
    null = np.all(b.actions == 0.0, axis=1)
    r.check(np.allclose(executed[null], 0.0, atol=1e-5), "alignment",
            f"{pid}: the null action moves nothing "
            f"(worst {np.abs(executed[null]).max(initial=0.0):.2g})")

    clamped = ~np.isclose(executed, b.actions, atol=1e-4).all(axis=1)
    r.add("PASS" if clamped.mean() < 0.25 else "WARN", "alignment",
          f"{pid}: {100 * clamped.mean():.1f}% of edges clamped or slid along the body")

    # Sampled, and differenced one edge at a time. `img[anchor_index] - img[next_index]`
    # over every edge of a full shard allocates ~8 GB of float32 for 20 000 edges at
    # 200x150 -- unnoticeable on a 168-frame debug shard and fatal at full scale. A few
    # thousand edges pin a correlation coefficient perfectly well.
    edges = np.arange(len(b))
    if len(edges) > 3000:
        edges = np.linspace(0, len(edges) - 1, 3000).astype(int)
    change = np.array([
        np.abs(b.images[b.anchor_index[e]].astype(np.int16)
               - b.images[b.next_index[e]].astype(np.int16)).mean() for e in edges])
    size = np.linalg.norm(
        b.actions[edges] / np.maximum(np.abs(b.actions).max(axis=0), 1e-9), axis=1)
    rho = float(np.corrcoef(size, change)[0, 1])
    r.check(rho > 0.15, "alignment",
            f"{pid}: image change tracks action size (rho = {rho:+.3f})")

    # The same correlation on a shuffled action column is the null this must beat.
    rng = np.random.default_rng(0)
    shuffled = float(np.corrcoef(rng.permutation(size), change)[0, 1])
    r.check(rho > abs(shuffled) + 0.1, "alignment",
            f"{pid}: and beats a shuffled action column ({shuffled:+.3f})")


def check_signal(b: TransitionBatch, pid: str, r: Report,
                 max_fans: int = 200) -> tuple[float, float]:
    """The null action's frame pair is two renders of one pose, so it *is* the floor.

    Capped at `max_fans`: the estimate is a median over fans and stops moving long before
    two thousand of them, while the image differences behind it are the most expensive
    thing in this script. The cap is reported rather than silent.
    """
    def diff(i: int, j: int) -> float:
        return float(np.abs(b.images[i].astype(np.int16)
                            - b.images[j].astype(np.int16)).mean()) / 255.0

    ratios, floors = [], []
    fans = b.groups()
    if len(fans) > max_fans:
        fans = [fans[i] for i in np.linspace(0, len(fans) - 1, max_fans).astype(int)]
    for g in fans:
        anchor = b.anchor_index[g][0]
        null = [i for i in g if np.all(b.actions[i] == 0.0)]
        acted = [i for i in g if not np.all(b.actions[i] == 0.0)]
        if not null or not acted:
            continue
        floor = diff(anchor, int(b.next_index[null[0]]))
        signal = float(np.mean([diff(anchor, int(b.next_index[i])) for i in acted]))
        if floor > 0:
            ratios.append(signal / floor)
            floors.append(floor)
    if not ratios:
        r.warn("signal", f"{pid}: no fan had both a null and a non-null action")
        return float("nan"), float("nan")
    ratios = np.array(ratios)
    median = float(np.median(ratios))
    sampled = f", {len(fans)} of {len(b.groups())} fans" if len(fans) < len(b.groups()) else ""
    level = "PASS" if median > 2.0 else "WARN" if median > 1.3 else "FAIL"
    r.add(level, "signal",
          f"{pid}: action signal / speckle floor = {median:.2f}x median, "
          f"{np.percentile(ratios, 5):.2f}x at the 5th pct, "
          f"{100 * (ratios < 1.3).mean():.0f}% of fans below 1.3x{sampled}")
    return median, float(np.mean(floors))


def check_coverage(b: TransitionBatch, pid: str, r: Report, max_action) -> None:
    acted = ~np.all(b.actions == 0.0, axis=1)
    filled = (np.abs(b.actions[acted]).max(axis=0) / max_action) if acted.any() else 0
    r.check(np.all(filled > 0.8), "coverage",
            f"{pid}: actions reach {np.round(100 * filled).astype(int).tolist()}% "
            "of the box on each axis")

    improved = b.improved[b.is_branch].mean()
    r.check(0.15 < improved < 0.85, "coverage",
            f"{pid}: {100 * improved:.0f}% of branch actions move toward the target "
            "(a demonstration would be ~100%)")

    visible = b.lumbar_visible().mean()
    level = "PASS" if visible > 0.5 else "WARN"
    r.add(level, "coverage",
          f"{pid}: a vertebra is in the imaging plane on {100 * visible:.0f}% of frames, "
          f"the target on {100 * b.target_visible().mean():.0f}%")

    # Hashed, not `np.unique(..., axis=0)`. That sorts the frames lexicographically as
    # 30 000-byte rows: fine for a debug shard of 168, and minutes per patient at the full
    # split's 23 100 -- which turned a QC pass into something slower than the generation it
    # was checking. A 64-bit digest collides at ~1e-11 over this many frames.
    digests = {hash(frame.tobytes()) for frame in b.images}
    r.check(len(digests) == len(b.images), "coverage",
            f"{pid}: all {len(b.images)} frames are distinct "
            f"({len(b.images) - len(digests)} duplicates)")


def check_windows(b: TransitionBatch, pid: str, r: Report) -> dict:
    counts = {n: len(b.windows(n)[0]) for n in (4, 8, 16)}
    r.check(counts[4] > 0 and counts[8] > 0, "windows",
            f"{pid}: DINO-WM(4) {counts[4]}, V-JEPA(8) {counts[8]}, "
            f"V-JEPA(16) {counts[16]}, branch fans {len(b.groups())}")
    return counts


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=tuple(MODES), default="debug")
    ap.add_argument("--root", type=Path, default=None,
                    help="override <mode root>/transitions")
    ap.add_argument("--subjects", nargs="*", default=list(SPLITS))
    ap.add_argument("--verify-all", action="store_true",
                    help="open every shard, not just the sampled ones. A killed writer "
                         "leaves a file whose zip header is intact and whose contents are "
                         "not, which only a real read finds -- one such file stopped a "
                         "caching run after two hours. ~10 s a shard.")
    ap.add_argument("--sample", type=int, default=0,
                    help="inspect this many shards per split instead of all of them; the "
                         "completeness check still covers every patient, because it reads "
                         "manifests rather than shards")
    ap.add_argument("--json", type=Path, default=None, help="also write the summary here")
    args = ap.parse_args()

    root = args.root or get_mode(args.mode).root / "transitions"
    r = Report()
    summary: dict = {"root": str(root), "splits": {}}
    seen: dict[str, str] = {}

    for split in args.subjects:
        files = sorted((root / split).glob("*.npz"))
        if not files:
            r.fail("splits", f"{split}: no shards under {root / split}")
            continue

        manifests = sorted((root / split).glob("meta_*.json"))
        r.check(bool(manifests), "splits",
                f"{split}: {len(manifests)} manifest(s) alongside {len(files)} shards")

        # A shard is one array task, and an array task can die on a bad node without
        # leaving anything behind but a gap. Counting files does not catch that -- the
        # remaining shards look complete -- so the manifests are the roll call: each one
        # names its own `k/n`, and a missing k is a shard that has to be resubmitted.
        reported, expected = set(), None
        for path in manifests:
            shard = json.loads(path.read_text()).get("run", {}).get("shard", "")
            if "of" in shard:
                k, n = shard.split("of")
                reported.add(int(k))
                expected = int(n)
        if expected:
            missing_shards = sorted(set(range(expected)) - reported)
            r.check(not missing_shards, "splits",
                    f"{split}: all {expected} shards reported in"
                    + (f" -- missing {missing_shards}, resubmit with --array="
                       f"{','.join(map(str, missing_shards))}" if missing_shards else ""))

        wanted = set()
        for path in manifests:
            wanted |= set(json.loads(path.read_text())
                          .get("split", {}).get("counts", {}))
        absent = sorted(wanted - {f.stem for f in files})
        r.check(not absent, "splits",
                f"{split}: every patient a manifest claims is on disk"
                + (f" -- absent: {absent[:8]}" if absent else f" ({len(files)})"))
        if manifests:
            m = json.loads(manifests[0].read_text())
            r.check(m.get("protocol", {}).get("policy_inputs") == ["images"], "splits",
                    f"{split}: manifest declares images as the only policy input")
            summary.setdefault("imaging", m.get("imaging"))
            r.check(m.get("imaging") == summary["imaging"], "splits",
                    f"{split}: renderer settings match the first split's")

        # Opening a shard means decompressing ~150 MB, and the full split has 292 of
        # them: a pass that reads every one takes longer than the generation did. The
        # structural and signal checks are looking for systematic faults, which a sample
        # finds; the per-patient roll call above already covers everyone.
        if args.verify_all:
            unreadable = []
            for f in files:
                try:
                    TransitionBatch.load(f)
                except Exception as exc:            # noqa: BLE001 - report, do not stop
                    unreadable.append(f"{f.stem} ({type(exc).__name__})")
            r.check(not unreadable, "splits",
                    f"{split}: every shard opens" +
                    (f" -- unreadable: {unreadable}" if unreadable else f" ({len(files)})"))

        inspected = files
        if args.sample and args.sample < len(files):
            inspected = [files[i] for i in
                         np.linspace(0, len(files) - 1, args.sample).astype(int)]
            r.warn("splits", f"{split}: inspecting {len(inspected)} of {len(files)} "
                             "shards; completeness still covers all")

        totals = {"frames": 0, "edges": 0, "windows4": 0, "windows8": 0, "fans": 0}
        for f in inspected:
            pid = f.stem
            if pid in seen:
                r.fail("splits", f"{pid} appears in both {seen[pid]} and {split} "
                       "-- a patient in two splits voids the cross-patient claim")
            seen[pid] = split

            b = TransitionBatch.load(f)
            check_structure(b, pid, r)
            check_alignment(b, pid, r)
            check_signal(b, pid, r)
            check_coverage(b, pid, r, np.array([4.0, 4.0, 0.2]))
            counts = check_windows(b, pid, r)
            totals["frames"] += len(b.images)
            totals["edges"] += len(b)
            totals["windows4"] += counts[4]
            totals["windows8"] += counts[8]
            totals["fans"] += len(b.groups())
        summary["splits"][split] = {"patients": len(files),
                                    "inspected": len(inspected), **totals}

    print(r.render())
    print("\n" + "=" * 72)
    for split, t in summary["splits"].items():
        print(f"  {split:5s} {t['patients']:3d} patients "
              f"({t['inspected']} inspected)  {t['frames']:8d} frames  "
              f"{t['edges']:8d} edges  {t['windows4']:7d} x4  {t['windows8']:7d} x8  "
              f"{t['fans']:6d} fans")
    print(f"\n  {r.failed} failed, {r.warned} warnings")
    if args.json:
        args.json.write_text(json.dumps(
            {**summary, "failed": r.failed, "warnings": r.warned,
             "rows": [{"level": a, "group": b, "message": c} for a, b, c in r.rows]},
            indent=2) + "\n")
    raise SystemExit(1 if r.failed else 0)


if __name__ == "__main__":
    main()

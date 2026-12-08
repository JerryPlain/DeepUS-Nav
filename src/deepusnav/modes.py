"""The two datasets, and the line between them.

``debug``
    Twelve patients. Exists to prove a pipeline runs end to end -- that a loader aligns
    its actions, that a gate fires, that a job script does what it says. **No number from
    it should be reported**: two validation patients give forty candidate sets, which
    cannot separate methods that differ by less than about seven points.

``main``
    All 417 patients, by the frozen split. This is the experiment.

Both read the same patient pool and differ only in which split file they load, so they
cannot drift apart.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class PipelineMode:
    patients: Path
    split: Path
    root: Path
    states_per_patient: int
    actions_per_state: int
    # Contiguous rollouts, generated into the same shard as the branches. Both
    # temporal baselines slide a window along an episode -- DINO-WM over 4 frames,
    # V-JEPA 2-AC over 8 or 16 -- and a branch is only ever two frames long, so
    # without these the shard trains neither of them.
    episodes_per_patient: int
    episode_length: int


# One asset pool, two splits. The debug mode is 12 ids inside its split file, never a
# second copy of the patients — a copy is what lets the two drift apart.
POOL = Path("data/patients")

#: `full` was the old name for `main`. Kept so that a command or a job script written
#: against it keeps working rather than silently resolving to `debug`.
LEGACY_MODES = {"full": "main"}

MODES = {
    "debug": PipelineMode(
        patients=POOL,
        split=Path("data/splits/debug.json"),
        root=Path("data/out/debug"),
        states_per_patient=20,
        actions_per_state=4,
        # 17 frames: two windows at V-JEPA's 16, fourteen at DINO-WM's 4. Enough for
        # a loader to be wrong in a way a debug run will actually show.
        episodes_per_patient=4,
        episode_length=16,
    ),
    # 20 000 states per subject was sized for SonoGym's 12 subjects, where states were
    # the only source of variety. With 292 training subjects the variety is in the
    # population, so the budget moves there: 2 000 x 292 is 4.7 M transitions and ~35 GB
    # (measured at 6.7 KB per compressed frame, 9 frames per state at K = 8), against
    # ~350 GB for the old number — the same encoder, an order of magnitude less disk,
    # and far more anatomies behind it.
    "main": PipelineMode(
        patients=POOL,
        split=Path("data/splits/full.json"),
        root=Path("data/out/main"),
        states_per_patient=2000,
        actions_per_state=8,
        # 5 100 rollout frames a patient against 18 000 branch frames: the branches
        # cost 9 frames per state because each is expanded K = 8 ways, while a rollout
        # amortises to ~1. The two hold a comparable number of distinct states, so this
        # buys the temporal baselines their entire training set for ~28 % more disk.
        episodes_per_patient=100,
        episode_length=50,
    ),
}


def get_mode(name: str) -> PipelineMode:
    """Resolve a mode name, accepting the retired `full` as an alias for `main`."""
    name = LEGACY_MODES.get(name, name)
    try:
        return MODES[name]
    except KeyError as exc:
        raise ValueError(
            f"unknown mode {name!r}; choose {' or '.join(MODES)}"
        ) from exc

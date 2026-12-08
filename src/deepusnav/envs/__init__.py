"""Navigation environment, transition data, and evaluation protocol.

``USNavEnv`` is the single source of transition semantics for both offline generation
and closed-loop evaluation. ``generate.py`` serializes contiguous rollouts for temporal
prediction and counterfactual branches for action ranking. ``protocol.py`` contains
episode and one-step decision metrics; frozen patient partitions live only in
:mod:`deepusnav.splits`.

A policy receives ultrasound images only. Commands, poses, labels, and target errors are
stored as supervision or evaluation metadata and are explicitly excluded by
``POLICY_INPUTS``.
"""

from .generate import (
    BRANCH,
    LUMBAR,
    MANIFEST_VERSION,
    POLICY_INPUTS,
    ROLLOUT,
    TransitionBatch,
    branch_transitions,
    generate_patient,
    generate_population,
    generation_manifest,
    rollout_transitions,
    sample_actions,
)
from .protocol import (
    EpisodeTrace,
    aggregate,
    decision_accuracy,
    episode_metrics,
)
from .usnav_env import NavTask, StepInfo, USNavEnv

__all__ = [
    "BRANCH",
    "LUMBAR",
    "MANIFEST_VERSION",
    "POLICY_INPUTS",
    "ROLLOUT",
    "EpisodeTrace",
    "NavTask",
    "StepInfo",
    "TransitionBatch",
    "USNavEnv",
    "aggregate",
    "branch_transitions",
    "decision_accuracy",
    "episode_metrics",
    "generate_patient",
    "generate_population",
    "generation_manifest",
    "rollout_transitions",
    "sample_actions",
]

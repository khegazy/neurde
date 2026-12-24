# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The rules that decide whether a run can resume under a changed config.

The file compares the stored config of a run with the current one by explicit diff, not
by path hash. A :class:`ResumePolicy` says which changes are allowed, which only warn
and which stop the resume. The file also stores and loads the resolved config of a run.

``neurde.apps`` and ``neurde/runtime/launch.py`` import it. It is separate from
``control/resume.py``, which carries the control state in a checkpoint. This file
compares configs and holds no run state.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import yaml

from neurde.config.components.launch import LaunchConfig
from neurde.utils.dict_utils import flatten_nested_dict
from neurde.utils.fs import PathLike, as_path


@dataclass(frozen=True)
class ResumePolicy:
    """
    Which config changes a resume allows, and which only warn.

    A path matches a pattern when it equals the pattern or starts with the pattern and a
    dot. A change that matches neither set stops the resume.

    Args:
        warn_only: Config paths whose change gives a warning.
        allowed: Config paths whose change passes silently.
    """

    warn_only: frozenset[str] = field(default_factory=frozenset)
    allowed: frozenset[str] = field(default_factory=frozenset)


class ResumeConfigMismatchError(Exception):
    """The error for a resume that violates a :class:`ResumePolicy`."""


def diff_configs(
    stored: dict[str, Any], current: dict[str, Any]
) -> dict[str, tuple[Any, Any]]:
    """
    Compare two configs leaf by leaf.

    Args:
        stored: The config the run was launched with.
        current: The config of the new launch.

    Returns:
        The dotted path of each leaf that differs, with the stored and the current
        value. A leaf that one config lacks has ``None`` there.
    """
    a = flatten_nested_dict(stored)
    b = flatten_nested_dict(current)
    diffs: dict[str, tuple[Any, Any]] = {}
    for key in sorted(set(a) | set(b)):
        if a.get(key) != b.get(key):
            diffs[key] = (a.get(key), b.get(key))
    return diffs


def _path_matches(path: str, patterns: frozenset[str]) -> bool:
    for pat in patterns:
        if path == pat or path.startswith(f"{pat}."):
            return True
    return False


def assert_resume_compatible(
    stored: dict[str, Any],
    current: dict[str, Any],
    policy: ResumePolicy,
) -> list[str]:
    """
    Compare the stored config with the current one under a policy.

    A change that the policy does not allow and does not mark warn-only raises an error.

    Args:
        stored: The config the run was launched with.
        current: The config of the new launch.
        policy: The rules for the changes.

    Returns:
        One warning message for each warn-only change.

    Raises:
        ResumeConfigMismatchError: If a change is neither allowed nor warn-only.
    """
    diffs = diff_configs(stored, current)
    warnings: list[str] = []
    for path, (old, new) in diffs.items():
        if _path_matches(path, policy.allowed):
            continue
        if _path_matches(path, policy.warn_only):
            warnings.append(f"resume override: {path}: {old!r} -> {new!r}")
            continue
        raise ResumeConfigMismatchError(
            f"Incompatible resume change at '{path}': {old!r} -> {new!r}"
        )
    return warnings


RESOLVED_CONFIG_FILENAME = "resolved_config.yaml"
"""The validated run config that a run was launched with, beside its checkpoints."""


def store_resolved_config(run_dir: PathLike, config: dict[str, Any]) -> None:
    """
    Write a config to ``<run_dir>/resolved_config.yaml`` unless the run has one.

    The config of the first launch is the run's, and a resume is compared against it.

    Args:
        run_dir: The run directory.
        config: The resolved config of the launch.
    """
    path = as_path(run_dir) / RESOLVED_CONFIG_FILENAME
    if path.exists():
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(config, sort_keys=False))


def load_resolved_config(run_dir: PathLike) -> dict[str, Any]:
    """
    Load the config that the run in a directory was launched with.

    Args:
        run_dir: The run directory.

    Returns:
        The stored config.

    Raises:
        FileNotFoundError: If the run has no stored config, because it started before
            runs stored one.
    """
    path = as_path(run_dir) / RESOLVED_CONFIG_FILENAME
    if not path.is_file():
        raise FileNotFoundError(
            f"{run_dir} has no {RESOLVED_CONFIG_FILENAME}: it was launched before runs "
            "stored their resolved config, so there is nothing to resume it against."
        )
    return yaml.safe_load(path.read_text())


_LAUNCH_RUNTIME_KEYS = frozenset(
    {
        *(f"launch.{name}" for name in LaunchConfig.model_fields if name != "tracker"),
        "precision.amp_enabled",
        "precision.amp_dtype",
    }
)
"""
The settings that a resume can change.

They are where and how the run executes, and whether its learned forwards autocast. The
``dtype`` of the precision is not one of them, because a checkpoint is in the precision
it was written in. Each policy lists the tracker on its own.
"""

DEFAULT_TRAIN_POLICY = ResumePolicy(
    warn_only=frozenset(
        {
            "runtime_logging",
            "launch.tracker",
            "simulation.boundary_conditions",
            "simulation.simulation_subdir",
            "simulation.obstacles",
        }
    ),
    allowed=frozenset(
        {
            "task.train.loop",
            # One-shot warm-start / branch-init pointers (set on first stage,
            # omitted or changed on later paths.resume_from continues).
            "task.train.from_checkpoint",
            "task.train.resume_scheduler",
            "task.train.resume_tracker",
            "task.train.resume_gradient_clipper",
            # Promoted into task.train at compose (root optimizer is stripped).
            "task.train.optimizer",
            *_LAUNCH_RUNTIME_KEYS,
            # A resume continues from its own checkpoints: the weights a run started
            # from matter only to its first launch.
            "weights",
            "paths",
            "io",
            "distributed",
        }
    ),
)

DEFAULT_SIMULATE_POLICY = ResumePolicy(
    warn_only=frozenset({"io", "runtime_logging"}),
    allowed=frozenset({*_LAUNCH_RUNTIME_KEYS, "launch.tracker", "paths", "task"}),
)


def effective_train_resume_policy(
    current: dict[str, Any],
    policy: ResumePolicy = DEFAULT_TRAIN_POLICY,
) -> ResumePolicy:
    """
    Return the resume policy for a training launch.

    Scaling cooldown branches resume weights from a seed milestone. They rebuild the LR
    scheduler at ``cooldown_from_step`` (``resume_scheduler=false``). The policy allows
    changes to the scheduler config only in that mode. A resume of the same run keeps
    the stored scheduler fixed while ``resume_scheduler`` is true, which is the default.

    Args:
        current: The config of the new launch.
        policy: The policy to start from.

    Returns:
        ``policy``, or a copy that also allows ``task.train.scheduler`` for a cooldown
        branch.
    """
    task = current.get("task")
    if not isinstance(task, dict):
        return policy
    train = task.get("train")
    if not isinstance(train, dict):
        return policy
    if train.get("resume_scheduler") is False:
        return ResumePolicy(
            warn_only=policy.warn_only,
            allowed=policy.allowed | frozenset({"task.train.scheduler"}),
        )
    return policy

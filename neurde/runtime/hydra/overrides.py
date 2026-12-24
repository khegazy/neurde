# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The command line, as Hydra reads it.

:func:`rewrite_overrides` turns what a user types into overrides that Hydra composes
natively. The rules are about where a key lives:

* A key that is not a config-group choice is a leaf, such as
  ``task.train.dataset.batch_size``, ``optimizer.lr`` or ``data_tier``. It gets ``++``,
  which sets the key whether or not the composed config has it. A key that no model
  declares is refused when the run validates, and the message names the field.
* A *case-owned* block lives under ``case``. These are the groups a case selects:
  ``physics``, ``collision``, ``lattice``, ``solver``, ``conservation_monitor``,
  ``io``, ``boundary_conditions``, ``sampling`` and ``forecast``. They are also the
  blocks a case carries: ``runtime_logging``, ``runtime_control`` and
  ``equilibrium_closure``. A user writes
  ``collision=bgk/bgk`` and ``io.save_every_n=5`` without the ``case.`` prefix, and they
  mean the case's.
* ``task=train_component`` and ``task=eval`` name a task whose recipe depends on its
  ``target``. The target is ``task.target=<name>`` or, for ``train_component``, the one
  component that ``model=`` learns. The choice becomes the recipe group of the target:
  ``train_closure``, ``train_collision``, ``eval_solver`` or ``eval_collision``.
* ``recipe=smoke`` is the recipe of the task being run
  (``task/train_solver@task.train``).
* ``data=[a,b]`` lists the cases a run trains on. Without a ``case=``, the first is the
  run's case.
* Hydra spells a group choice for a case-owned group ``group@case.key=choice``. So
  ``boundary_conditions=open_ends`` is
  ``boundary_conditions@case.boundary_conditions=open_ends``. The spelling is
  ``+group@case.key=…`` when the case does not select that group itself. The case file
  says which.

Everything else stays as typed, because it is Hydra's own spelling. That covers
``task=``, ``launch=``, ``optimizer=``, ``~key``, ``hydra.*`` and a flag such as
``--cfg job``.

This file is separate from ``compose.py``, which imports it. It reads only the strings,
the project's file layout and the defaults list of the case, so it needs no Hydra
session.
"""

from __future__ import annotations

from collections.abc import Sequence
from functools import cache

import yaml

from neurde.config.project import Project

CASE_OWNED_GROUPS = {
    "physics": "physics",
    "collision": "collision",
    "lattice": "lattice",
    "solver": "solver",
    "conservation_monitor": "conservation_monitor",
    "io": "io",
    "boundary_conditions": "boundary_conditions",
    "sampling": "sampling",
    "forecast": "forecast",
}
"""
The config groups a case selects, and the ``case`` key under which each is composed.

A user chooses them on the command line without the ``case.`` prefix.
"""

OVERLAID_BLOCKS = ("io", "runtime_logging", "runtime_control")
"""
The root blocks that a case can overlay.

Compose merges the block of the case into the root one
(:func:`neurde.runtime.hydra.compose.fold_case_blocks`). The command line writes the
block of the case.
"""

CASE_OWNED_BLOCKS = (
    *OVERLAID_BLOCKS,
    "equilibrium_closure",
)
"""Every key that is not a group and whose root spelling means the case's."""


def _task_option(task: str, items: Sequence[str]) -> str:
    """
    The config option of a task: its name, or its name and target.

    Args:
        task: The value of ``task=``.
        items: The overrides, to read ``task.target=`` and ``model=`` from.

    Returns:
        ``train_closure`` or ``train_collision`` for ``train_component``, and
        ``eval_solver`` or ``eval_collision`` for ``eval``. Any other task is its own
        option.

    Raises:
        ValueError: If ``train_component`` has no ``task.target`` and ``model=`` does not
            learn exactly one of the closure and the collision.
    """
    if task not in ("train_component", "eval"):
        return task
    stated = {
        key.lstrip("+"): value for key, _, value in (i.partition("=") for i in items)
    }
    target = stated.get("task.target")
    if task == "eval":
        return f"eval_{target or 'solver'}"
    if target is None:
        path = Project.current().models / f"{stated.get('model')}.yaml"
        learned = (
            set(yaml.safe_load(path.read_text()) or {}) if path.is_file() else set()
        )
        parts = {"equilibrium_closure": "closure", "collision": "collision"}
        found = [name for key, name in parts.items() if key in learned]
        if len(found) != 1:
            raise ValueError(
                "train_component trains a closure or the collision: give "
                "task.target=closure or task.target=collision"
                + (
                    " (model= names a model that learns both)"
                    if found
                    else " and model="
                )
            )
        target = found[0]
    return f"train_{target}"


@cache
def _config_groups(project: Project) -> frozenset[str]:
    """The config group names: the ``configs/`` directories, ``case`` and ``model``."""
    return frozenset(
        {p.name for p in project.configs.iterdir() if p.is_dir()} | {"case", "model"}
    )


@cache
def _case_selected_groups(project: Project, case: str) -> frozenset[str]:
    """The config groups a case file selects in its own ``defaults:`` list."""
    path = project.simulations / f"{case}.yaml"
    if not path.is_file():
        return frozenset()
    defaults = (yaml.safe_load(path.read_text()) or {}).get("defaults") or []
    return frozenset(
        str(key).removeprefix("override ").lstrip("/").split("@")[0]
        for entry in defaults
        if isinstance(entry, dict)
        for key in entry
    )


def rewrite_overrides(overrides: Sequence[str] | None) -> list[str]:
    """
    Rewrite overrides into the form that Hydra composes natively.

    Rewriting the output of this function changes nothing.

    Args:
        overrides: The overrides as a user types them, or ``None``.

    Returns:
        The overrides in Hydra's own spelling.

    Raises:
        ValueError: If ``recipe=`` appears without ``task=``.
    """
    items = list(overrides or [])
    listed = next(
        (item for item in items if item.startswith(("data=[", "++data=["))), None
    )
    if listed and not any(item.lstrip("+").startswith("case=") for item in items):
        first = listed.partition("[")[2].rstrip("]").split(",")[0].strip()
        items.insert(0, f"case={first}")
    case = next(
        (
            value
            for key, _, value in (item.partition("=") for item in items)
            if key.lstrip("+") == "case"
        ),
        None,
    )
    project = Project.current()
    selected = _case_selected_groups(project, case) if case else frozenset()
    # Hydra takes the last ``task=``: a test or a launcher puts its own after a default.
    task = next(
        (
            value
            for key, _, value in reversed([item.partition("=") for item in items])
            if key == "task"
        ),
        None,
    )
    option = None if task is None else _task_option(task, items)

    rewritten = []
    for item in items:
        key, sep, value = item.partition("=")
        bare = key.lstrip("+")
        if not sep or key.startswith(("-", "~")) or bare.startswith("hydra"):
            rewritten.append(item)
            continue
        name = bare.split("@")[0]
        if name == "recipe":
            if option is None:
                raise ValueError("recipe=... names a task's recipe: give task=... too")
            rewritten.append(f"task/{option}@task.train{sep}{value}")
            continue
        if key == "task":
            rewritten.append(f"task={_task_option(value, items)}")
            continue
        if "." not in name and name.split("/")[0] in _config_groups(project):
            if name in CASE_OWNED_GROUPS and "@" not in bare:
                prefix = "" if name in selected else "+"
                item = f"{prefix}{name}@case.{CASE_OWNED_GROUPS[name]}{sep}{value}"
            rewritten.append(item)
            continue
        head, _, rest = bare.partition(".")
        if head in CASE_OWNED_GROUPS:
            bare = f"case.{CASE_OWNED_GROUPS[head]}.{rest}"
        elif head in CASE_OWNED_BLOCKS:
            bare = f"case.{bare}"
        rewritten.append(f"++{bare}{sep}{value}")
    return rewritten

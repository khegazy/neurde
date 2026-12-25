# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Render sweep parameters and run directories as Hydra command-line overrides.

The launchers, the scaling campaign and its submit script build override lists with
these functions. The file imports only YAML. The scaling code can use it without the
Hydra imports of the launchers.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import datetime

import yaml


def _flow_scalar(value: object) -> str:
    if isinstance(value, str):
        return value
    if isinstance(value, bool):
        return "true" if value else "false"
    if value is None:
        return "null"
    if isinstance(value, int | float):
        return str(value)
    # YAML folds a long line at 80 columns, and a newline inside an override is not Hydra's
    # grammar.
    rendered = yaml.safe_dump(
        value, default_flow_style=True, sort_keys=False, width=float("inf")
    ).strip()
    return rendered.removesuffix("\n")


def render_override(key: str, value: object) -> str:
    """
    Render one ``key=value`` Hydra override.

    A string stays as it is. A bool becomes ``true`` or ``false``, ``None`` becomes
    ``null`` and a number goes through ``str``. Any other value becomes one line of
    flow-style YAML.

    Args:
        key: The Hydra config path, such as ``paths.run_dir``.
        value: The value of the override.

    Returns:
        The override text.
    """
    return f"{key}={_flow_scalar(value)}"


def name_datasets(overrides: Sequence[str]) -> list[str]:
    """
    Spell the simulation of a trial as the dataset it reads (``data=[...]``).

    A campaign names each problem by its simulation. A task that reads data takes no
    ``sim=``, except a synthetic stream, which has no dataset.

    Args:
        overrides: The overrides of one trial.

    Returns:
        The overrides, with ``sim=X`` as ``data=[X]`` for a task that reads data.
    """
    tasks = [
        item.partition("=")[2] for item in overrides if item.lstrip("+")[:5] == "task="
    ]
    # Hydra takes the last ``task=``.
    reads = bool(tasks) and tasks[-1].startswith(("train", "eval", "coarse_grain"))
    if not reads or any("synthetic" in item for item in overrides):
        return list(overrides)
    # A point that names its datasets exactly keeps them.
    named = any(item.lstrip("+").startswith("data=") for item in overrides)
    spelled = []
    for item in overrides:
        if not item.lstrip("+").startswith("sim="):
            spelled.append(item)
        elif not named:
            spelled.append(f"data=[{item.partition('=')[2]}]")
    return spelled


def params_to_overrides(
    params: Mapping[str, object],
    *,
    base_overrides: list[str] | None = None,
) -> list[str]:
    """
    Render a parameter mapping as a list of Hydra overrides.

    Args:
        params: The override value of each Hydra key.
        base_overrides: The overrides that come first. ``None`` for none.

    Returns:
        The base overrides, then one override for each entry of *params* in its order.
    """
    overrides = list(base_overrides or [])
    overrides.extend(render_override(key, value) for key, value in params.items())
    return overrides


def override_value(overrides: list[str], key: str) -> str | None:
    """
    Return the value of a Hydra override.

    Args:
        overrides: The override strings, each ``key=value``.
        key: The Hydra config path to look for.

    Returns:
        The text after ``key=`` in the first matching override, or ``None`` if there is
        none.
    """
    prefix = f"{key}="
    for item in overrides:
        if item.startswith(prefix):
            return item.split("=", 1)[1]
    return None


def concrete_hydra_run_dir(paths_run_dir: str, *, stamp: str | None = None) -> str:
    """
    Build a ``hydra.run.dir`` that the command line accepts, under ``paths.run_dir``.

    Nested OmegaConf interpolations such as
    ``${paths.run_dir}/hydra/job_${oc.env:STAMP,...}`` are valid in YAML. They are not
    valid as Hydra command-line overrides, because a nested ``${}`` fails the override
    grammar. The function resolves a concrete path at submit time instead.

    Args:
        paths_run_dir: The value of ``paths.run_dir``. Trailing slashes are removed.
        stamp: The suffix of the directory name. Default: the current time as
            ``%y%m%d_%H%M%S_%f``.

    Returns:
        The path ``<paths_run_dir>/hydra/job_<stamp>``.
    """
    resolved_stamp = stamp or datetime.now().strftime("%y%m%d_%H%M%S_%f")
    root = paths_run_dir.rstrip("/")
    return f"{root}/hydra/job_{resolved_stamp}"

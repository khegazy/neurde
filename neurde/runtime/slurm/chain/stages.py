# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The stages of a Slurm chain: split a command line into stages and edit their overrides.

The file splits the tokens after ``--`` on ``---`` into stages. It splits each stage
into its ``app=`` token and its Hydra overrides. It adds the ``task`` and
``paths.resume_from`` overrides that a chain needs.

``cli.py`` imports it. It is separate from ``cli.py`` because these functions only
handle lists of strings and need no argparse and no subprocess.
"""

from __future__ import annotations

from neurde.runtime.slurm.submit import VALID_APPS, AppName, parse_app_name

STAGE_SEPARATOR = "---"

_APP_DEFAULT_TASK: dict[str, str] = {
    "simulate": "simulate",
    "coarse_grain": "coarse_grain",
}


def ensure_task_override(app: str, hydra: list[str]) -> list[str]:
    """
    Add ``task=…`` when the app has a single canonical task name.

    Args:
        app: The app name.
        hydra: The Hydra overrides of the stage.

    Returns:
        ``hydra`` unchanged if it has a ``task=`` token or the app has several tasks.
        Otherwise a new list with ``task=<name>`` first.
    """
    if any(token.startswith("task=") for token in hydra):
        return hydra
    default = _APP_DEFAULT_TASK.get(app)
    if default is None:
        return hydra
    return [f"task={default}", *hydra]


def parse_stage(tokens: list[str]) -> tuple[AppName, list[str]]:
    """
    Split the ``app=…`` token from the Hydra overrides of one stage.

    The function drops ``---`` tokens. It checks the app name with
    :func:`parse_app_name`.

    Args:
        tokens: The tokens of one stage.

    Returns:
        The app name and the remaining Hydra overrides.

    Raises:
        ValueError: If the stage has no ``app=`` token or more than one.
    """
    app: str | None = None
    hydra: list[str] = []
    for token in tokens:
        if token == STAGE_SEPARATOR:
            continue
        if token.startswith("app="):
            if app is not None:
                raise ValueError("each stage must contain exactly one app=… token")
            app = token.split("=", 1)[1]
        else:
            hydra.append(token)
    if app is None:
        raise ValueError(f"each stage requires app=… ({', '.join(sorted(VALID_APPS))})")
    return parse_app_name(app), hydra


def split_pipeline_stages(argv: list[str]) -> list[list[str]]:
    """
    Split the tokens after ``--`` on ``---`` into one token list for each stage.

    Args:
        argv: The tokens after ``--``.

    Returns:
        The token list of each stage, in order.

    Raises:
        ValueError: If ``argv`` is empty, has two adjacent ``---`` tokens, or ends with
            one.
    """
    if not argv:
        raise ValueError("pipeline requires at least one stage after --")

    stages: list[list[str]] = []
    current: list[str] = []
    for token in argv:
        if token == STAGE_SEPARATOR:
            if not current:
                raise ValueError("empty pipeline stage (adjacent ---)")
            stages.append(current)
            current = []
        else:
            current.append(token)
    if not current:
        raise ValueError("pipeline must not end with ---")
    stages.append(current)
    return stages


def hydra_value(overrides: list[str], key: str) -> str | None:
    """
    Find the value of the first override with a given key.

    Args:
        overrides: The Hydra overrides.
        key: The key to find, without ``=``.

    Returns:
        The text after ``key=``, or ``None`` if no override sets the key.
    """
    prefix = f"{key}="
    for override in overrides:
        if override.startswith(prefix):
            return override[len(prefix) :]
    return None


def with_resume_from(overrides: list[str], run_dir: str) -> list[str]:
    """
    Add ``paths.resume_from`` to the overrides unless they set it.

    Args:
        overrides: The Hydra overrides of a stage.
        run_dir: The run directory that the continuation resumes from.

    Returns:
        A new list. It has ``paths.resume_from=<run_dir>`` at the end if the overrides
        did not set it.
    """
    if hydra_value(overrides, "paths.resume_from") is not None:
        return list(overrides)
    return [*overrides, f"paths.resume_from={run_dir}"]

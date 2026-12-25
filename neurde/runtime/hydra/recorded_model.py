# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The model of an evaluation, read from the training run that wrote its weights.

A training run stores its config beside its checkpoints (``resolved_config.yaml``). An
evaluation that names ``weights`` takes ``model`` from there, so it does not state it
again and cannot state another. ``compose.py`` calls :func:`apply_recorded_model` before
the steps that read the model. It is a separate file because it reads run directories.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, cast

from omegaconf import DictConfig, OmegaConf, open_dict

from neurde.checkpoints.files import resolve_weights_ref
from neurde.config.task_models import EVAL_TASKS
from neurde.runtime.resume import RESOLVED_CONFIG_FILENAME, load_resolved_config


def _run_of(checkpoint: Path) -> Path | None:
    """The run directory of a checkpoint file: ``<run>/checkpoints[/<name>]/<file>``."""
    for directory in checkpoint.parents[:3]:
        if (directory / RESOLVED_CONFIG_FILENAME).is_file():
            return directory
    return None


def _over(recorded: dict[str, Any], stated: dict[str, Any]) -> dict[str, Any]:
    """
    Lay what the run states over a recorded model.

    A component that states its ``type`` replaces the recorded one. Without a ``type``
    it holds single values, which go on top of the recorded one.

    Returns:
        The merged model, a new dictionary.
    """
    merged = dict(recorded)
    for key, value in stated.items():
        was = merged.get(key)
        if isinstance(value, dict) and isinstance(was, dict) and "type" not in value:
            merged[key] = _over(was, value)
        elif value is not None:
            merged[key] = value
    return merged


def apply_recorded_model(cfg: DictConfig) -> None:
    """
    Give an evaluation the model of the runs that wrote its weights.

    Each entry of ``weights`` adds the model of its run, ``solver`` last. What the run
    states under ``model`` goes on top. The step changes nothing for another task, for an
    evaluation with no weights (the numeric baseline) and for a surrogate, whose network
    is part of the simulation.

    Args:
        cfg: The composed root config, which the function updates in place.

    Raises:
        ValueError: If no weights were written by a run that stored its config and the
            run states no ``model``.
    """
    weights = cfg.get("weights")
    if cfg.task.name not in EVAL_TASKS or not weights:
        return
    if OmegaConf.select(cfg, "solver.type") == "surrogate":
        return
    block = cfg.get("model")
    stated = (
        None
        if block is None
        else cast("dict[str, Any]", OmegaConf.to_container(block, resolve=False))
    )
    recorded: dict[str, Any] = {}
    found = False
    for name in sorted(weights, key=lambda name: name == "solver"):
        run = _run_of(resolve_weights_ref(weights[name], name))
        if run is None:
            continue
        found = True
        recorded = _over(recorded, load_resolved_config(run).get("model") or {})
    if not found:
        if stated is None:
            raise ValueError(
                f"the weights {dict(weights)} are not from a run that stored its config "
                f"({RESOLVED_CONFIG_FILENAME}): name the model with model=<name>"
            )
        return
    with open_dict(cfg):
        cfg.model = OmegaConf.create(_over(recorded, stated or {}))

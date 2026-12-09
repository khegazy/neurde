# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Track experiments with W&B, MLflow or nothing, through one tracker interface.

The package holds the interface, the backends and the functions that build a tracker.
Build a tracker with :func:`tracker_from_config`, which is preferred, or with
:func:`get_tracker`. The default backend is ``none``, which gives a
:class:`NullTracker`.
"""

from __future__ import annotations

from omegaconf import DictConfig

from .base import ExperimentTracker, NullTracker
from .factory import (
    TRACKER_RUN_META_FILE,
    config_payload_to_omegaconf,
    logging_cfg_from_tracker,
    tracker_from_config,
)
from .neurde_bridge import sanitize_for_omegaconf

__all__ = [
    "ExperimentTracker",
    "NullTracker",
    "TRACKER_RUN_META_FILE",
    "get_tracker",
    "tracker_from_config",
    "logging_cfg_from_tracker",
    "config_payload_to_omegaconf",
    "sanitize_for_omegaconf",
]


def get_tracker(
    backend: str,
    cfg: DictConfig,
    logging_cfg: DictConfig,
    run_id: str | None = None,
) -> ExperimentTracker:
    """
    Create the tracker of a backend.

    Prefer :func:`tracker_from_config` when you start from a :class:`TrackerConfig`. A
    backend module that cannot import its package, such as ``wandb`` or ``mlflow``,
    raises ``ImportError``.

    Args:
        backend: ``wandb``, ``mlflow`` or ``none``.
        cfg: The full Hydra config. The backend logs it as the hyperparameters of the
            run.
        logging_cfg: The ``logging`` block that :func:`logging_cfg_from_tracker` builds.
            Its ``tracker`` entry holds the settings of the tracker.
        run_id: The MLflow run to resume. ``None`` starts a new run. The other backends
            ignore it.

    Returns:
        The tracker. Backend ``none`` gives a :class:`NullTracker` with the
        ``interactive_plots`` setting of ``logging_cfg``.

    Raises:
        ValueError: If ``backend`` is not ``wandb``, ``mlflow`` or ``none``.
    """
    if backend == "none":
        tracker_cfg = getattr(logging_cfg, "tracker", {})
        interactive = (
            bool(tracker_cfg.get("interactive_plots", False)) if tracker_cfg else False
        )
        return NullTracker(interactive_plots=interactive)

    if backend == "wandb":
        from .wandb import WandbTracker

        return WandbTracker(cfg, logging_cfg)

    if backend == "mlflow":
        from .mlflow import MlflowTracker

        return MlflowTracker(cfg, logging_cfg, run_id=run_id)

    raise ValueError(
        f"Unknown experiment tracking backend: '{backend}'. "
        f"Available backends: 'wandb', 'mlflow', 'none'."
    )

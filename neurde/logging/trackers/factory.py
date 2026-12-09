# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Build experiment trackers from the :class:`TrackerConfig` of a run.

The apps, the training logger and the scaling analysis import this file. It holds the
``logging`` block that :func:`get_tracker` expects, the sanitized config payload and
:func:`tracker_from_config`. It is separate from the package ``__init__``, because it
depends on :class:`TrackerConfig` and the process log. A backend that fails to import or
start degrades to :class:`NullTracker` here, in one place. The function imports
``get_tracker`` when it runs, because the package imports this file.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from omegaconf import DictConfig, OmegaConf

from neurde.config.components.launch import TrackerConfig
from neurde.logging.stdio import NeurdeProcessLog
from neurde.logging.trackers.base import ExperimentTracker, NullTracker
from neurde.logging.trackers.neurde_bridge import sanitize_for_omegaconf

log = NeurdeProcessLog(__name__)

TRACKER_RUN_META_FILE = "tracker_run.json"


def logging_cfg_from_tracker(
    tracker: TrackerConfig,
    *,
    run_name: str | None = None,
    group: str | None = None,
    tags: list[str] | None = None,
    run_tag: str | None = None,
    extra_init_kwargs: Mapping[str, Any] | None = None,
) -> DictConfig:
    """
    Build the OmegaConf ``logging`` block that :func:`get_tracker` expects.

    The shared fields come from the :class:`TrackerConfig`. A caller can enrich the run
    name, the group and the tags, for example with the automatic tags of training. A
    caller can also pass extra W&B init keywords, such as the resume id and ``dir``.

    Args:
        tracker: The tracker settings.
        run_name: The run name. ``None`` selects ``tracker.run_name``.
        group: The run group. ``None`` selects ``tracker.group``.
        tags: The tags. ``None`` selects ``tracker.tags``.
        run_tag: The tag of the run, which the backends record. ``None`` records none.
        extra_init_kwargs: The extra keywords of ``wandb.init``, such as ``id``,
            ``resume`` and ``dir``.

    Returns:
        The block, with ``backend`` (``none`` when the tracker is disabled) and the
        ``tracker`` entry of the settings.
    """
    name = run_name if run_name is not None else tracker.run_name
    resolved_group = group if group is not None else tracker.group
    resolved_tags = list(tags) if tags is not None else list(tracker.tags)
    payload: dict[str, Any] = {
        "backend": tracker.backend if tracker.enabled else "none",
        "tracker": {
            "enabled": tracker.enabled,
            "interactive_plots": tracker.interactive_plots,
            "project": tracker.project,
            "entity": tracker.entity,
            "run_name": name,
            "group": resolved_group,
            "tags": resolved_tags,
            "run_tag": run_tag,
            "tracking_uri": tracker.tracking_uri,
            "insecure_tls": tracker.insecure_tls,
            "username": tracker.username,
            "extra_init_kwargs": dict(extra_init_kwargs or {}),
        },
    }
    return OmegaConf.create(payload)


def config_payload_to_omegaconf(payload: Mapping[str, Any] | None) -> DictConfig:
    """
    Sanitize a plain mapping into a config for the hyperparameters of a tracker.

    Args:
        payload: The mapping to log. ``None`` gives an empty config.

    Returns:
        The config. A payload that does not sanitize to a dict is wrapped as
        ``{"value": ...}``.
    """
    safe = sanitize_for_omegaconf(dict(payload or {}))
    return OmegaConf.create(safe if isinstance(safe, dict) else {"value": safe})


def tracker_from_config(
    tracker: TrackerConfig,
    *,
    is_master: bool = True,
    config_payload: Mapping[str, Any] | None = None,
    run_id: str | None = None,
    run_name: str | None = None,
    group: str | None = None,
    tags: list[str] | None = None,
    run_tag: str | None = None,
    extra_init_kwargs: Mapping[str, Any] | None = None,
    logger: NeurdeProcessLog | None = None,
) -> ExperimentTracker:
    """
    Construct a tracker from a :class:`TrackerConfig`.

    A non-master rank, a disabled tracker and the backend ``none`` give a
    :class:`NullTracker`. A failed import or start also gives a :class:`NullTracker`,
    with a warning. A tracker is telemetry, and a backend failure must not stop the run.

    Args:
        tracker: The tracker settings.
        is_master: Whether this process is the master rank. Other ranks track nothing.
        config_payload: The mapping that the backend logs as the hyperparameters of the
            run.
        run_id: The MLflow run to resume. ``None`` starts a new run.
        run_name: The run name. ``None`` selects ``tracker.run_name``.
        group: The run group. ``None`` selects ``tracker.group``.
        tags: The tags. ``None`` selects ``tracker.tags``.
        run_tag: The tag of the run, which the backends record.
        extra_init_kwargs: The extra keywords of ``wandb.init``.
        logger: The log that receives the warnings. ``None`` selects the log of this
            module.

    Returns:
        The tracker.
    """
    emit = logger or log
    if not is_master or not tracker.enabled or tracker.backend == "none":
        return NullTracker(interactive_plots=tracker.interactive_plots)

    from neurde.logging.trackers import get_tracker

    logging_cfg = logging_cfg_from_tracker(
        tracker,
        run_name=run_name,
        group=group,
        tags=tags,
        run_tag=run_tag,
        extra_init_kwargs=extra_init_kwargs,
    )
    cfg = config_payload_to_omegaconf(config_payload)
    backend = tracker.backend
    try:
        return get_tracker(backend, cfg, logging_cfg, run_id=run_id)
    except ImportError as exc:
        emit.warning(
            "Could not import %s (%s). Install with `pip install neurde[tracking]` "
            "or disable launch.tracker. Using NullTracker.",
            backend,
            exc,
        )
        return NullTracker()
    # A tracker is telemetry: any backend failure must not kill the run.
    except Exception as exc:
        emit.warning(
            "Failed to initialize %s tracker (%s). Using NullTracker.",
            backend,
            exc,
        )
        return NullTracker()

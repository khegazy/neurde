# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The steps that every run takes before it runs: process, seed, dtype and announcement.

``init_launch`` starts the process, seeds it, reads the dtype, and announces the
resolved config and its provenance. ``announce_run_config`` is the announcement alone.

The training and evaluation contexts call ``init_launch``. The check, coarse-grain and
optimize-grid apps call ``announce_run_config``. The file is separate from
``neurde.runtime.distributed.process`` because it reads the run config, the resume store
and the run provenance. The file ``process.py`` depends on none of them.
"""

from __future__ import annotations

import logging
from pathlib import Path

import torch
import yaml

from neurde.config.plain import to_plain_value
from neurde.config.run_models import NeurdeRunConfig
from neurde.logging.console_color import apply_neurde_stdout_format
from neurde.runtime.distributed.process import ProcessConfig, init_process
from neurde.runtime.resume import RESOLVED_CONFIG_FILENAME, store_resolved_config
from neurde.runtime.run_provenance import record_run_launch
from neurde.utils.device import set_seed
from neurde.utils.fs import as_path
from neurde.utils.signal_handler import (
    clear_shutdown_request,
    install_signal_handler,
)

_RUN_CONFIG_LOGGER = logging.getLogger("neurde.config")


def hydra_task_overrides() -> list[str]:
    """
    Return the command-line overrides of the running Hydra task.

    Returns:
        The override strings. The list is empty when no Hydra run is active.
    """
    try:
        from hydra.core.hydra_config import HydraConfig

        hydra_cfg = HydraConfig.get()
        return list(hydra_cfg.overrides.task or [])
    except (ValueError, AttributeError):
        return []


def announce_run_config(
    run_cfg: NeurdeRunConfig,
    process_config: ProcessConfig | None = None,
) -> None:
    """
    Announce the resolved run config and its provenance on the master rank.

    The function stores the resolved config once and logs where, when ``paths.run_dir``
    is set. It records the launch provenance sidecar. When ``paths.resume_from`` is the
    run directory, it logs that the run resumes. Call it after the process starts, so
    that the gate uses ``process_config.is_master``, the same notion as trackers and
    stdio.

    Args:
        run_cfg: The resolved run config.
        process_config: The config of this process. ``None`` means a single-process app,
            such as check or coarse-grain, and counts as master.
    """
    is_master = True if process_config is None else process_config.is_master
    if not is_master:
        return

    resume_from = run_cfg.paths.resume_from
    if resume_from and run_cfg.paths.run_dir:
        resume_dir = Path(resume_from).expanduser().resolve()
        if Path(run_cfg.paths.run_dir).expanduser().resolve() == resume_dir:
            _RUN_CONFIG_LOGGER.info(
                "Resuming training: paths.run_dir=%s (paths.resume_from)",
                resume_dir,
            )

    overrides = hydra_task_overrides()
    plain = to_plain_value(run_cfg)
    stored = None
    if run_cfg.paths.run_dir:
        store_resolved_config(run_cfg.paths.run_dir, plain)
        stored = as_path(run_cfg.paths.run_dir) / RESOLVED_CONFIG_FILENAME
        record_run_launch(
            run_dir=str(run_cfg.paths.run_dir),
            simulation_name=run_cfg.simulation_name,
            case_id=run_cfg.simulation.id,
            task=run_cfg.task.name,
            resume_from=str(resume_from) if resume_from else None,
            hydra_overrides=overrides or None,
        )
    _RUN_CONFIG_LOGGER.info(
        "Resolved run config: %s", stored or "not stored (no paths.run_dir)"
    )
    _RUN_CONFIG_LOGGER.debug(
        "Resolved run config:\n%s", yaml.safe_dump(plain, sort_keys=False).rstrip()
    )


def init_launch(run_cfg: NeurdeRunConfig) -> tuple[ProcessConfig, torch.dtype]:
    """
    Set up the process, the seed and the dtype of a run.

    The function applies the stdout format, clears a pending shutdown request and
    installs the signal handler. It seeds with ``launch.seed``, starts the process, and
    announces the run config.

    Args:
        run_cfg: The resolved run config.

    Returns:
        The pair ``(process_config, dtype)``. They are the config of this process and
        the torch dtype of ``precision.torch_dtype``.
    """
    apply_neurde_stdout_format()
    clear_shutdown_request()
    install_signal_handler()
    set_seed(run_cfg.launch.seed)
    process_config = init_process(
        is_distributed=run_cfg.distributed.is_distributed,
        is_slurm=run_cfg.distributed.is_slurm,
        backend=run_cfg.distributed.backend,
        device_type=run_cfg.launch.device,
    )
    announce_run_config(run_cfg, process_config)
    dtype = run_cfg.precision.torch_dtype
    return process_config, dtype

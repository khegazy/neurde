# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Define RuntimeLoggingConfig, the ``runtime_logging:`` block, and its cadence readers.

The step gates that use the cadence are in :mod:`neurde.utils.cadence`. This file holds
the pydantic model and the readers that turn it into rollout cadences.
:mod:`neurde.simulation` and :mod:`neurde.training` import them from the config layer.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from pydantic import BaseModel, ConfigDict

if TYPE_CHECKING:
    import torch

    from neurde.config.components.plots import PlotsConfig
    from neurde.logging import NeurdeProcessLog

DEFAULT_RUNTIME_LOG_EVERY_N = 500


class RuntimeLoggingConfig(BaseModel):
    """
    The periodic step cadence for simulation rollouts and training.

    ``every_n`` is the step interval of the active loop. It counts physics solver steps
    during simulate and eval rollouts and optimizer steps during training. In training
    it sets the console and tracker metrics, the validation, the periodic checkpoints
    and the memory snapshots. Set ``every_n: 0`` to disable those periodic training
    events.

    ``store_cell_maps`` is the master memory gate for the per-cell maps, such as the
    Newton and NR iteration counts. They are mesoscopic fields stored as uint8. When
    false, ``io.record_cell_maps`` and ``plots.simulate.cell_maps`` are forced off. With
    cell maps enabled, keep equilibrium ``max_iterations`` and entropic ``max_iterations``
    at or below 255. Compose does not validate this.

    Training suppresses the ``[rollout]`` and ``[sim_stats]`` lines through
    ``model.runtime.suppress_rollout_logs``, which is not a config field. Scaling
    milestone checkpoints use ``task.train.loop.save_milestone_steps``. Those are
    explicit global steps and not this cadence. The periodic checkpoints of this cadence
    rotate and leave no milestone behind.
    """

    model_config = ConfigDict(extra="forbid")

    # The step interval of the periodic events. It counts solver steps in a rollout and
    # optimizer steps in training. A value of 0 or less turns them off.
    every_n: int = DEFAULT_RUNTIME_LOG_EVERY_N
    # The master gate for the per-cell maps, stored as uint8.
    # ``False`` forces ``io.record_cell_maps`` and ``plots.simulate.cell_maps`` off.
    store_cell_maps: bool = False


def parse_runtime_log_every_n(cfg: RuntimeLoggingConfig) -> int:
    """
    Return the non-negative cadence of a ``runtime_logging`` block.

    Args:
        cfg: The ``runtime_logging`` block.

    Returns:
        ``every_n``, or 0 if it is negative.
    """
    return max(0, cfg.every_n)


def parse_plot_cell_maps(plots_cfg: PlotsConfig) -> tuple[bool, str]:
    """
    Parse ``plots.simulate.cell_maps``.

    Args:
        plots_cfg: The plotting config of the run.

    Returns:
        A tuple of two elements. The first is whether cell-map plots are enabled and
        log to a tracker. The second is the tracker prefix.
    """
    simulate = plots_cfg.simulate
    if simulate is None:
        return False, "sim_stats/cell_maps"
    cell_maps = simulate.cell_maps
    prefix = cell_maps.tracker_prefix or "sim_stats/cell_maps"
    return cell_maps.enabled and cell_maps.log_tracker, prefix


def rollout_logging_enabled(
    *,
    every_n: int,
    suppress_rollout_logs: bool,
    logger: NeurdeProcessLog | None,
) -> bool:
    """
    Tell whether periodic rollout console telemetry emits.

    Args:
        every_n: The cadence in steps. A value of 0 or less disables the telemetry.
        suppress_rollout_logs: Whether the run suppresses the rollout logs, as training
            does.
        logger: The process logger, or None when there is none.

    Returns:
        True if the cadence is positive, a logger exists and the run does not suppress
        the logs.
    """
    if every_n <= 0:
        return False
    if logger is None:
        return False
    return not suppress_rollout_logs


@dataclass(frozen=True)
class ResolvedRolloutLogging:
    """
    The rollout logging cadences of one run, after the gates have applied.

    Args:
        runtime_log_enabled: Whether periodic rollout telemetry emits.
        every_n: The cadence in steps, or 0 when the telemetry does not emit.
        perf_sync_every_n: The cadence in steps at which the rollout loop calls
            ``torch.cuda.synchronize`` before it times a step. It is ``every_n`` on a
            CUDA device and 0 otherwise.
        io_progress_every_n: The accepted-step cadence of the heartbeat.
        io_stats_every_n: The cadence in steps of the I/O statistics. It equals
            ``every_n``.
    """

    runtime_log_enabled: bool
    every_n: int
    perf_sync_every_n: int
    io_progress_every_n: int
    io_stats_every_n: int


def resolve_rollout_logging(
    *,
    runtime_log_cfg: RuntimeLoggingConfig,
    suppress_rollout_logs: bool,
    logger: NeurdeProcessLog | None,
    device: torch.device | None,
) -> ResolvedRolloutLogging:
    """
    Resolve the heartbeat and sim-stats cadence of a rollout, for LBM and finite-volume.

    Args:
        runtime_log_cfg: The ``runtime_logging`` block.
        suppress_rollout_logs: Whether the run suppresses the rollout logs, as training
            does.
        logger: The process logger, or None when there is none.
        device: The device of the run, or None.

    Returns:
        The resolved cadences.
    """
    every_n = parse_runtime_log_every_n(runtime_log_cfg)
    runtime_log_enabled = rollout_logging_enabled(
        every_n=every_n,
        suppress_rollout_logs=suppress_rollout_logs,
        logger=logger,
    )
    if not runtime_log_enabled:
        every_n = 0
    perf_sync_every_n = (
        every_n if every_n > 0 and device is not None and device.type == "cuda" else 0
    )
    return ResolvedRolloutLogging(
        runtime_log_enabled=runtime_log_enabled,
        every_n=every_n,
        perf_sync_every_n=perf_sync_every_n,
        io_progress_every_n=every_n,
        io_stats_every_n=every_n,
    )

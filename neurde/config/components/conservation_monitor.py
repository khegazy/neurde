# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Define ConservationMonitorConfig, the ``conservation_monitor:`` block of a run.

The block sets which invariants a rollout checks, how much drift it tolerates and what
happens on a breach. ``mass_rel``, ``momentum_rel`` and ``energy_rel`` are the thresholds.
This file is separate
because :mod:`neurde.simulation.conservation` reads it and case_models embeds it.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict

ConservationExpect = Literal["closed", "open", "source"]
ConservationAction = Literal["log_only", "warn", "fail"]


class ConservationMonitorConfig(BaseModel):
    """
    The global monitor of the conserved quantities for rollouts of accepted steps.

    The cadence follows ``runtime_logging.every_n`` and there is no separate interval.
    When that cadence is ``0``, the monitor skips periodic samples. If ``enabled``,
    ``check_at_end`` still runs a final ledger check.
    """

    model_config = ConfigDict(extra="forbid")

    # ``False`` turns the monitor off. It then takes no sample, not even the final one
    # of ``check_at_end``.
    enabled: bool = False
    # closed: mass must stay near M0. open and source: log only, with no mass failure or warning.
    expect: ConservationExpect = "closed"
    # What a breach of a tolerance does when ``expect`` is ``closed``. ``log_only`` logs
    # it at info level, ``warn`` logs a warning and ``fail`` raises
    # ``ConservationViolationError``.
    action: ConservationAction = "warn"
    # The thresholds of the relative drift. They apply only when ``expect`` is
    # ``closed``. The mass check is the primary one: |M - M0| / max(|M0|, eps).
    mass_rel: float = 1e-8
    # Optional |P - P0| / max(|P0|, eps) per component. None does not enforce it.
    momentum_rel: float | None = None
    # Optional |E - E0| / max(|E0|, eps). None does not enforce it.
    energy_rel: float | None = None
    # Always sample once after the last accepted step when enabled.
    check_at_end: bool = True
    # Tracker / console metric prefix.
    tracker_prefix: str = "conservation"

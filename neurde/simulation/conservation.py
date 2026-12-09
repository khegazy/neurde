# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The conservation ledger and monitor of a rollout.

The monitor samples the global mass, and optionally the momentum and the energy, on the
cadence of ``runtime_logging.every_n``. It compares each sample with the first one.

A sample is a sum over the cells, not an integral. The fields that the monitor reads sit
on one grid whose cells have one volume. The volume is a common factor of every sample,
so it cancels in each relative drift. The checks and the tolerances read only those
drifts. The absolute values in the logs and the tracker are in units of that volume.

The config module holds the policy
(:class:`~neurde.config.components.conservation_monitor.ConservationMonitorConfig`). This
file holds the running state that the policy checks. ``RolloutState`` builds the
monitor, and the loop samples it.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import torch
import torch.distributed as dist
from torch import Tensor

from neurde.config.components.conservation_monitor import ConservationMonitorConfig
from neurde.logging import NeurdeProcessLog
from neurde.runtime.distributed.collectives import (
    all_reduce_scalar,
    process_group_ready,
)
from neurde.utils.cadence import should_log_every_n_step
from neurde.utils.scalar import as_float
from neurde.utils.tensor import dtype_eps

if TYPE_CHECKING:
    from neurde.solver.base import BaseSolver

CONSERVATION_LOG_PREFIX = "[conservation] "


class ConservationViolationError(RuntimeError):
    """The error for a closed invariant that drifts when ``action`` is ``fail``."""


@dataclass
class ConservationTotals:
    """
    The sums over the cells of the conserved densities at one sample.

    A sum is the domain integral divided by the cell volume. The volume cancels in the
    relative drift from the first sample.

    Args:
        mass: The sum of the mass observable over the batch, the channels and the cells.
        momentum: One sum of ``rho * u`` over the batch and the cells, for each velocity
            component.
        energy: The sum of ``rho * e`` when ``specific_energy`` is present. Otherwise
            ``None``.
    """

    mass: float
    momentum: tuple[float, ...]
    energy: float | None = None


@dataclass
class ConservationLedger:
    """
    The running baseline and the last sample, for drift checks.

    Args:
        mass0: The mass of the first sample. ``None`` before any sample.
        momentum0: The momentum of the first sample. ``None`` before any sample.
        energy0: The energy of the first sample. ``None`` when the first sample has
            none.
        last: The latest sample. ``None`` before any sample.
        last_step: The accepted step of the latest sample.
        samples: The number of samples that ``update`` recorded.
        violations: The number of samples that broke a tolerance.
    """

    mass0: float | None = None
    momentum0: tuple[float, ...] | None = None
    energy0: float | None = None
    last: ConservationTotals | None = None
    last_step: int = 0
    samples: int = 0
    violations: int = 0

    def seed_if_needed(self, totals: ConservationTotals) -> None:
        """
        Take the baseline from ``totals`` if the ledger has none yet.

        Args:
            totals: The sample that becomes the baseline.
        """
        if self.mass0 is None:
            self.mass0 = totals.mass
            self.momentum0 = totals.momentum
            self.energy0 = totals.energy

    def update(self, step: int, totals: ConservationTotals) -> None:
        """
        Record a sample as the latest one, seeding the baseline if needed.

        Args:
            step: The accepted step of the sample.
            totals: The sample.
        """
        self.seed_if_needed(totals)
        self.last = totals
        self.last_step = step
        self.samples += 1


def _reduce_sum_scalar(value: float, *, distributed: bool) -> float:
    if not (distributed and process_group_ready()):
        return value
    return all_reduce_scalar(value, world_size=dist.get_world_size())


def conserved_totals_from_observables(
    observables: Mapping[str, Tensor],
    *,
    mass_observable: str,
    distributed: bool = False,
) -> ConservationTotals:
    """
    Sum the macroscopic conserved densities over the cells of the domain.

    The sums have no cell volume, which cancels in the drift from the first sample. The
    totals are ``mass = Σ ρ``, ``momentum_α = Σ ρ u_α`` and, when
    ``specific_energy`` is present, ``energy = Σ ρ e``. Here ρ is the observable
    ``mass_observable``: the physics' ``density``, or the ``height`` of a shallow layer. Under
    domain decomposition, pass ``distributed=True`` so that the function all-reduces the
    rank-local sums.

    Args:
        observables: The carrier's observables. It holds ρ under the key ``mass_observable``,
            ``velocity`` with shape ``(B, D, *)`` and ``specific_energy``. The last two
            are optional.
        mass_observable: The key of the observable that is the mass.
        distributed: Whether to all-reduce the sums over the ranks.

    Returns:
        The mass, one momentum sum per velocity component, and the energy or ``None``.

    Raises:
        KeyError: If ``observables`` has no tensor under the key ``mass_observable``.
    """
    density = observables.get(mass_observable)
    if density is None or not isinstance(density, Tensor):
        raise KeyError(
            f"observables[{mass_observable!r}] required for conservation monitor"
        )

    # Sum over batch + channels + space (all cells of the brick, no cell volume).
    mass_local = float(density.detach().sum().to(dtype=torch.float64).item())
    mass_total = _reduce_sum_scalar(mass_local, distributed=distributed)

    velocity = observables.get("velocity")
    momentum: list[float] = []
    if isinstance(velocity, Tensor):
        # density (B,1,*), velocity (B,D,*) — broadcast channel.
        rho_u = density.detach() * velocity.detach()
        for d in range(velocity.shape[1]):
            m_local = float(rho_u[:, d].sum().to(dtype=torch.float64).item())
            momentum.append(_reduce_sum_scalar(m_local, distributed=distributed))

    energy = None
    specific = observables.get("specific_energy")
    if isinstance(specific, Tensor):
        e_local = float(
            (density.detach() * specific.detach()).sum().to(dtype=torch.float64).item()
        )
        energy = _reduce_sum_scalar(e_local, distributed=distributed)

    return ConservationTotals(mass=mass_total, momentum=tuple(momentum), energy=energy)


@dataclass
class ConservationMonitor:
    """
    The monitor that samples the conserved totals on the runtime-logging cadence.

    Args:
        config: The monitor policy: what to expect, the tolerances and the action on a
            violation.
        mass_observable: The observable whose sum over the cells is the mass, which is the physics'
            own.
        dtype: The precision whose epsilon floors the baseline in a relative drift.
        log_every_n: The sampling cadence in accepted steps. Zero samples only when
            forced.
        logger: The log that receives the sample lines and the violation messages. With
            ``None`` nothing is logged, and a violation under ``action: fail`` still
            raises.
        distributed: Whether the sums are all-reduced over the ranks.
        ledger: The running baseline and the latest sample. The default is an empty
            ledger.
    """

    config: ConservationMonitorConfig
    mass_observable: str
    dtype: torch.dtype = torch.float64
    log_every_n: int = 0
    logger: NeurdeProcessLog | None = None
    distributed: bool = False
    ledger: ConservationLedger = field(default_factory=ConservationLedger)

    def _rel_drift(self, value: float, baseline: float) -> float:
        denom = max(abs(baseline), dtype_eps(self.dtype))
        return abs(value - baseline) / denom

    def seed(self, observables: Mapping[str, Tensor]) -> None:
        """
        Capture the baseline mass, momentum and energy once.

        The call comes after the initial observables and before the step loop. It does
        nothing when the monitor is disabled or has a baseline.

        Args:
            observables: The carrier's observables after the initial condition.
        """
        if not self.config.enabled or self.ledger.mass0 is not None:
            return
        totals = conserved_totals_from_observables(
            observables,
            mass_observable=self.mass_observable,
            distributed=self.distributed,
        )
        self.ledger.seed_if_needed(totals)
        self.ledger.last = totals
        self.ledger.last_step = 0

    def should_sample(self, step_idx: int, *, force: bool = False) -> bool:
        """
        Tell whether the monitor samples at a step.

        Args:
            step_idx: The accepted step.
            force: Whether to sample whatever the cadence says.

        Returns:
            True when ``force`` is set or the step falls on the cadence ``log_every_n``.
        """
        if force:
            return True
        return should_log_every_n_step(
            step_idx, self.log_every_n, skip_nonpositive=True
        )

    def observe(
        self,
        step_idx: int,
        observables: Mapping[str, Tensor],
        *,
        force: bool = False,
        emit_log: bool = True,
    ) -> dict[str, float]:
        """
        Update the ledger and, optionally, log and enforce the tolerances.

        The monitor raises ``ConservationViolationError`` when ``action`` is ``fail``
        and a closed invariant drifts beyond its tolerance.

        Args:
            step_idx: The accepted step.
            observables: The carrier's observables.
            force: Whether to sample whatever the cadence says.
            emit_log: Whether to write the log lines.

        Returns:
            The tracker metrics, keyed ``<prefix>/<name>``. The dict is empty when the
            monitor is disabled or does not sample.
        """
        if not self.config.enabled:
            return {}
        if not self.should_sample(step_idx, force=force):
            return {}

        totals = conserved_totals_from_observables(
            observables,
            mass_observable=self.mass_observable,
            distributed=self.distributed,
        )
        self.ledger.update(step_idx, totals)
        assert self.ledger.mass0 is not None

        mass_rel = self._rel_drift(totals.mass, self.ledger.mass0)
        metrics: dict[str, float] = {
            "mass": as_float(totals.mass),
            "mass_rel_drift_from_t0": as_float(mass_rel),
            "mass0": as_float(self.ledger.mass0),
        }
        if self.ledger.last is not None and self.ledger.samples > 1:
            # Previous sample is overwritten; use step delta vs baseline only
            # for the primary signal. Keep abs delta from t0 for dashboards.
            metrics["mass_delta_from_t0"] = as_float(totals.mass - self.ledger.mass0)

        for i, p in enumerate(totals.momentum):
            metrics[f"momentum_{i}"] = as_float(p)
            if self.ledger.momentum0 is not None and i < len(self.ledger.momentum0):
                metrics[f"momentum_{i}_rel_drift_from_t0"] = as_float(
                    self._rel_drift(p, self.ledger.momentum0[i])
                )

        if totals.energy is not None and self.ledger.energy0 is not None:
            metrics["energy"] = as_float(totals.energy)
            metrics["energy_rel_drift_from_t0"] = as_float(
                self._rel_drift(totals.energy, self.ledger.energy0)
            )

        violations = self._violations(totals)
        metrics["violations"] = float(len(violations))
        if violations:
            self.ledger.violations += 1

        prefix = self.config.tracker_prefix or "conservation"
        tracker = {f"{prefix}/{k}": v for k, v in metrics.items()}

        if emit_log:
            self._emit(step_idx, metrics, violations)

        return tracker

    def _violations(self, totals: ConservationTotals) -> list[str]:
        if self.config.expect != "closed":
            return []
        msgs: list[str] = []
        tol = self.config
        assert self.ledger.mass0 is not None
        mass_rel = self._rel_drift(totals.mass, self.ledger.mass0)
        if mass_rel > tol.mass_rel:
            msgs.append(
                f"mass_rel_drift={mass_rel:.3e} > mass_rel={tol.mass_rel:.3e} "
                f"(M={totals.mass:.8g}, M0={self.ledger.mass0:.8g})"
            )
        if tol.momentum_rel is not None and self.ledger.momentum0 is not None:
            for i, p in enumerate(totals.momentum):
                if i >= len(self.ledger.momentum0):
                    break
                d = self._rel_drift(p, self.ledger.momentum0[i])
                if d > tol.momentum_rel:
                    msgs.append(
                        f"momentum_{i}_rel_drift={d:.3e} > "
                        f"momentum_rel={tol.momentum_rel:.3e}"
                    )
        if (
            tol.energy_rel is not None
            and totals.energy is not None
            and self.ledger.energy0 is not None
        ):
            d = self._rel_drift(totals.energy, self.ledger.energy0)
            if d > tol.energy_rel:
                msgs.append(
                    f"energy_rel_drift={d:.3e} > energy_rel={tol.energy_rel:.3e}"
                )
        return msgs

    def _emit(
        self,
        step_idx: int,
        metrics: dict[str, float],
        violations: list[str],
    ) -> None:
        logger = self.logger
        if logger is None:
            if violations and self.config.action == "fail":
                raise ConservationViolationError(
                    f"conservation check failed at step={step_idx}: "
                    + "; ".join(violations)
                )
            return

        mass = metrics.get("mass", float("nan"))
        mass_rel = metrics.get("mass_rel_drift_from_t0", float("nan"))
        logger.info(
            "%sstep=%s  mass=%.8g  mass_rel_drift_from_t0=%.3e  expect=%s",
            CONSERVATION_LOG_PREFIX,
            step_idx,
            mass,
            mass_rel,
            self.config.expect,
        )
        if not violations:
            return
        msg = f"{CONSERVATION_LOG_PREFIX}violation at step={step_idx}: " + "; ".join(
            violations
        )
        if self.config.action == "fail":
            logger.error(msg)
            raise ConservationViolationError(msg)
        if self.config.action == "warn":
            logger.warning(msg)
        else:
            logger.info(msg)

    @property
    def mass_rel_drift(self) -> float | None:
        """The relative mass drift from the first sample, ``None`` before a baseline."""
        if self.ledger.mass0 is None or self.ledger.last is None:
            return None
        return as_float(self._rel_drift(self.ledger.last.mass, self.ledger.mass0))

    def to_summary_metrics(self) -> dict[str, float]:
        """
        Return the run-level scalars for the tracker summaries.

        Returns:
            The final mass, its relative drift, the sample count and the violation
            count. The dict is empty before the monitor has a baseline and a latest
            sample.
        """
        mass_rel = self.mass_rel_drift
        if mass_rel is None or self.ledger.last is None:
            return {}
        prefix = self.config.tracker_prefix or "conservation"
        return {
            f"{prefix}/mass_final": as_float(self.ledger.last.mass),
            f"{prefix}/mass_rel_drift_final": mass_rel,
            f"{prefix}/samples": float(self.ledger.samples),
            f"{prefix}/violation_events": float(self.ledger.violations),
        }

    def summary_log_lines(self) -> list[str]:
        """
        Return the rollout summary lines of the ledger.

        Returns:
            The lines of the summary. The list is empty before the monitor has a
            baseline and a latest sample.
        """
        if self.ledger.mass0 is None or self.ledger.last is None:
            return []
        mass_rel = self._rel_drift(self.ledger.last.mass, self.ledger.mass0)
        return [
            "rollout summary",
            (
                f"samples={self.ledger.samples}  "
                f"mass0={self.ledger.mass0:.8g}  "
                f"mass_final={self.ledger.last.mass:.8g}"
            ),
            (
                f"mass_rel_drift_final={mass_rel:.3e}  "
                f"violation_events={self.ledger.violations}  "
                f"expect={self.config.expect}"
            ),
        ]


def attach_conservation_monitor(
    solver: BaseSolver,
    *,
    mass_observable: str,
    log_every_n: int,
    runtime_log_enabled: bool,
) -> ConservationMonitor | None:
    """
    Build a monitor for this rollout and store it on ``solver.runtime``.

    If the solver has no enabled monitor config, the function stores ``None``
    instead.

    Args:
        solver: The solver of the run.
        mass_observable: The observable whose sum over the cells is the mass.
        log_every_n: The sampling cadence in accepted steps.
        runtime_log_enabled: Whether the monitor logs through the solver's log.

    Returns:
        The monitor, or ``None`` when the config is absent or disabled.
    """
    cfg = solver.conservation_monitor_config
    if cfg is None or not cfg.enabled:
        solver.runtime.conservation_monitor = None
        return None
    dd = solver.context.layout
    distributed = dd.enabled and solver.process_config.world_size > 1
    mon = ConservationMonitor(
        config=cfg,
        mass_observable=mass_observable,
        dtype=solver.numeric.dtype,
        log_every_n=log_every_n,
        logger=solver.logger if runtime_log_enabled else None,
        distributed=distributed,
    )
    solver.runtime.conservation_monitor = mon
    return mon


def finalize_conservation_rollout(
    monitor: ConservationMonitor | None,
    *,
    accepted_step: int,
    observables: Mapping[str, Tensor],
    runtime_log_enabled: bool,
) -> dict[str, float]:
    """
    Take the end-of-rollout sample and return the summary scalars.

    The sample is taken when ``check_at_end`` is set and the last sample is not at the
    final step. The tracker metrics of that sample are not returned.

    Args:
        monitor: The monitor of the rollout. ``None`` when monitoring is off.
        accepted_step: The accepted steps taken in the rollout.
        observables: The carrier's observables at the end.
        runtime_log_enabled: Whether the end sample writes its log lines.

    Returns:
        The summary scalars of the monitor, or an empty dict when ``monitor`` is
        ``None``.
    """
    if monitor is None:
        return {}
    if monitor.config.check_at_end and monitor.ledger.last_step != accepted_step:
        monitor.observe(
            accepted_step,
            observables,
            force=True,
            emit_log=runtime_log_enabled,
        )
    return monitor.to_summary_metrics()


__all__ = [
    "CONSERVATION_LOG_PREFIX",
    "ConservationLedger",
    "ConservationMonitor",
    "ConservationTotals",
    "ConservationViolationError",
    "attach_conservation_monitor",
    "conserved_totals_from_observables",
    "finalize_conservation_rollout",
]

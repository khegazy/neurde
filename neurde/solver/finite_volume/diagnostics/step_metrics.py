# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
What one accepted finite-volume step reports about itself, as typed samples.

The samples hold the step controls, and ``SimulationStatistics`` records them. ``StepMetrics`` builds them.

It is a separate file because the solver imports ``StepMetrics`` and wires it to the
diagnostics and the time-stepping policy. ``StepMetrics`` itself never imports the solver.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, ClassVar

from neurde.simulation.metrics import MetricKinds, StepSample

if TYPE_CHECKING:
    from neurde.solver.finite_volume.diagnostics import StabilizerDiagnostics
    from neurde.solver.finite_volume.timestepping.policy import FiniteVolumeTimeStepping


@dataclass(frozen=True)
class FiniteVolumeStepMetrics(StepSample):
    """
    Solver step controls for one accepted finite-volume step.

    Args:
        dt: The step.
        cfl: The CFL number of the step.
    """

    dt: float
    cfl: float

    kinds: ClassVar[MetricKinds] = MetricKinds(
        means=("dt", "cfl"),
        peaks=frozenset({"cfl"}),
        # The heartbeat's ``[finite_volume]`` snapshot line already carries them.
        on_console=False,
    )


class StepMetrics:
    """
    The step metrics of a finite-volume run, built from what the step already counts.

    :meth:`enable_telemetry` switches the diagnostics on. The time-stepping policy holds
    the ``trial_dt`` and the CFL number of the step. The object holds those two by
    reference and holds no solver.

    Args:
        diagnostics: The diagnostics that count and capture once telemetry is on.
        step_policy: The time-stepping policy that holds ``trial_dt`` and ``cfl``.
    """

    def __init__(
        self,
        *,
        diagnostics: StabilizerDiagnostics,
        step_policy: FiniteVolumeTimeStepping,
    ) -> None:
        self.diagnostics = diagnostics
        self.step_policy = step_policy

    def enable_telemetry(self) -> None:
        """Count and capture from here on."""
        self.diagnostics.telemetry_enabled = True

    def finite_volume_step(self) -> FiniteVolumeStepMetrics:
        """
        Report the step that the time-stepping policy took.

        Returns:
            The ``dt`` and the CFL number of the step.
        """
        return FiniteVolumeStepMetrics(
            dt=self.step_policy.trial_dt,
            cfl=self.step_policy.cfl,
        )


__all__ = ["FiniteVolumeStepMetrics", "StepMetrics"]

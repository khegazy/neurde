# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Emitters and drives for the exact acoustic reference (`neurde.reference.acoustic`), and
the acoustic physics' own run of the same source.

The reference and the physics take the same Ricker wavelet, the same Gaussian source
profile on the same nodes, so that what differs between their fields is the physics.
"""

from __future__ import annotations

import numpy as np
import torch
from neurde.config.common.sources import MultipoleSourceConfig
from neurde.reference.acoustic import Emitter
from neurde.reference.acoustic.sources import (
    RECORD_OFFSET,
    Waveform,
    gaussian_monopole,
    ricker,
    ricker_integral,
    viscous_monopole,
)
from neurde.units.relaxation import viscous_time_of
from tests.support.acoustic_standing_wave import THETA_0
from tests.support.cases import compose_case, set_multipole_sources
from tests.support.solvers import build_solver, rollout_from_observables

__all__ = [
    "RECORD_OFFSET",
    "Waveform",
    "acoustic_ricker_monopole",
    "gaussian_monopole",
    "point",
    "ricker",
    "ricker_integral",
    "row",
    "viscous_monopole",
]


def point(
    depth: float,
    lateral: float,
    waveform: Waveform,
    *,
    weight: float = 1.0,
    direction: tuple[float, float] | None = None,
) -> Emitter:
    """One node: a monopole, or a dipole along *direction*."""
    return Emitter(
        depth=torch.tensor([depth], dtype=torch.float64),
        lateral=torch.tensor([lateral], dtype=torch.float64),
        weight=torch.tensor([weight], dtype=torch.float64),
        waveform=waveform,
        kind="monopole" if direction is None else "dipole",
        direction=(0.0, 0.0) if direction is None else direction,
    )


def row(
    depth: float, period: int, waveform: Waveform, *, weight: float = 1.0
) -> Emitter:
    """An emitter on every node of a lateral period: a plane wave."""
    return Emitter(
        depth=torch.full((period,), depth, dtype=torch.float64),
        lateral=torch.arange(period, dtype=torch.float64),
        weight=torch.full((period,), weight, dtype=torch.float64),
        waveform=waveform,
    )


def acoustic_ricker_monopole(
    *,
    grid: int,
    steps: int,
    frequency: float,
    amplitude: float,
    width: float,
    tau: float | None = None,
) -> np.ndarray:
    """
    ``rho' (t, x, y)`` of the acoustic physics driven by a Gaussian monopole at the
    centre of a periodic *grid* by *grid* box at rest, whose gain is the Ricker wavelet
    of `ricker` (the case's clock is the step).

    The relaxation time is *tau*, the case's own by default.
    """
    center = grid // 2
    source = MultipoleSourceConfig(
        type="monopole",
        control_id="source",
        position=[center + 0.5, center + 0.5],  # the middle of the cell
        amplitude=amplitude,
        width=width,
        drive={
            "gain": {
                "type": "ricker",
                "frequency": frequency,
                "delay": 2.5 / frequency,
            }
        },
    )
    run_cfg = compose_case(
        "acoustic/dipole",
        [
            f"case.discretization.spatial.grid=[{grid},{grid}]",
            f"case.discretization.temporal.grid={steps}",
            *(
                []
                if tau is None
                else [
                    "++case.physics.parameters.kinematic_viscosity="
                    f"{viscous_time_of(tau) * THETA_0!r}"
                ]
            ),
        ],
    )
    set_multipole_sources(run_cfg, [source])
    solver, _ = build_solver(run_cfg)
    uniform = {
        "density": torch.ones(1, 1, grid, grid, dtype=torch.float64),
        "velocity": torch.zeros(1, 2, grid, grid, dtype=torch.float64),
        "temperature": torch.full((1, 1, grid, grid), 1.0 / 3.0, dtype=torch.float64),
    }
    density = rollout_from_observables(solver, uniform, steps=steps)["density"]
    return density[0, 0].double().numpy() - 1.0

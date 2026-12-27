# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""The fields the sensor and limiter tests read: a ``(1, C, N, N)`` box of a gas."""

from __future__ import annotations

import torch
from neurde.fields import Fields
from neurde.fields.variables.scoped import component_variables
from neurde.solver.lbm.collisions.entropic.entropic import EntropicBGK

N = 8
UNIT = (1.0, 1.0)
"""The lattice's cells: unit spacings."""
OPEN = (False, False)
"""A box with open faces on both axes: nothing wraps."""
PERIODIC = (True, True)
TAU = 0.8
DTYPE = torch.float64


def field(values: torch.Tensor) -> torch.Tensor:
    """``(N, N)`` values as a ``(1, 1, N, N)`` field."""
    return values.to(DTYPE)[None, None]


def step_in_x(low: float, high: float) -> torch.Tensor:
    """A jump between the cells ``N//2 - 1`` and ``N//2``, uniform along y."""
    x = torch.arange(N)[:, None].expand(N, N)
    return field(torch.where(x < N // 2, low, high))


def carrier(
    pressure: torch.Tensor,
    velocity: torch.Tensor | None = None,
    *,
    density: float = 1.0,
) -> Fields:
    """What a sensor or a limiter reads, on the ``(1, 1, N, N)`` grid."""
    catalog = component_variables(
        spatial_ndim=2,
        dist_labels=("F", "Feq"),
        observable_labels=("density", "velocity", "pressure", "temperature"),
        mesoscopic_labels=("time_scale", "shock_time_scale", "nonequilibrium_entropy"),
    ).with_variables(*EntropicBGK.variables(2))
    ones = torch.ones((1, 1, N, N), dtype=DTYPE)
    populations = torch.full((1, 9, N, N), 1.0 / 9.0, dtype=DTYPE)
    return Fields.build(
        catalog=catalog,
        dists={"F": populations.clone(), "Feq": populations.clone()},
        mesoscopic={"time_scale": TAU * ones},
        observables={
            "density": density * ones,
            "pressure": pressure,
            "temperature": ones,
            "velocity": torch.zeros((1, 2, N, N), dtype=DTYPE)
            if velocity is None
            else velocity,
        },
        units="lattice",
        data_normalization="none",
    )

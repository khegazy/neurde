# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""The cells of a gas that hold a discontinuity, found from its observables
(`neurde/solver/finite_volume/transport/discontinuities.py`)."""

from __future__ import annotations

import pytest
import torch
from neurde.solver.finite_volume.reconstruction.schemes import ThincReconstruction
from neurde.solver.finite_volume.transport.discontinuities import (
    along_populations,
    discontinuity_flags,
)

NX, NY = 40, 6
SCHEME = ThincReconstruction("teno6thinc", 3, 6)


def uniform_gas() -> dict[str, torch.Tensor]:
    shape = (1, 1, NX, NY)
    return {
        "density": torch.ones(shape, dtype=torch.float64),
        "velocity": torch.zeros((1, 2, NX, NY), dtype=torch.float64),
        "temperature": torch.ones(shape, dtype=torch.float64),
    }


def step_along_x(values: torch.Tensor, at: int, share: float = 0.5) -> None:
    """Zero before cell *at* of the ``x`` axis, one after it, the cell holding *share*
    (in place, added to what is there)."""
    values[..., at + 1 :, :] += 1.0
    values[..., at, :] += share


def flags_of(gas: dict[str, torch.Tensor], axis: int = 0, **kw) -> torch.Tensor:
    return discontinuity_flags(
        SCHEME, gas, axis, mass_observable="density", periodic=False, **kw
    )


@pytest.mark.parametrize("quantity", ["density", "temperature"])
def test_a_jump_of_the_density_or_the_pressure_flags_the_cell_that_holds_it(
    quantity: str,
) -> None:
    gas = uniform_gas()
    step_along_x(gas[quantity], 20)

    flags = flags_of(gas)

    assert flags.shape == (1, 1, NX, NY)
    assert flags.dtype == torch.bool
    assert flags[0, 0, :, 3].nonzero().flatten().tolist() == [20]
    assert bool((flags == flags[..., :1]).all())  # the same in every row


def test_a_jump_of_the_velocity_alone_is_not_flagged() -> None:
    """A vortex sheet is a jump of the velocity only: the Lax tube is worse with the
    velocity in the criterion, so a sheet is not stepped."""
    gas = uniform_gas()
    step_along_x(gas["velocity"][:, 1:2], 20)

    assert not bool(flags_of(gas).any())


def test_a_jump_along_x_is_no_discontinuity_along_y() -> None:
    gas = uniform_gas()
    step_along_x(gas["density"], 20)

    assert bool(flags_of(gas, axis=0).any())
    assert not bool(flags_of(gas, axis=1).any())


def test_a_uniform_gas_and_a_smooth_wave_hold_none() -> None:
    gas = uniform_gas()
    phase = torch.arange(NX, dtype=torch.float64).view(1, 1, NX, 1) * 2 * torch.pi / NX
    gas["density"] = gas["density"] + 0.1 * torch.sin(phase)

    assert not bool(
        discontinuity_flags(
            SCHEME, gas, 0, mass_observable="density", periodic=True
        ).any()
    )


def test_a_cell_whose_criterion_reads_a_solid_cell_is_not_flagged() -> None:
    gas = uniform_gas()
    step_along_x(gas["density"], 20)
    reach = SCHEME.detection_radius
    beyond, within = (torch.zeros((NX, NY), dtype=torch.bool) for _ in range(2))
    beyond[20 + reach + 1, :] = True
    within[20 + reach, :] = True

    assert bool(flags_of(gas, solid=beyond)[0, 0, 20, 0])
    assert not bool(flags_of(gas, solid=within)[0, 0, 20, 0])


def test_a_flag_is_broadcast_over_the_axes_of_a_population() -> None:
    flag = torch.ones(2, 1, 5, 4, dtype=torch.bool)

    scalar = along_populations(flag, torch.zeros(2, 9, 5, 4))
    vector = along_populations(flag, torch.zeros(2, 9, 3, 5, 4))

    assert scalar.shape == (2, 1, 5, 4)
    assert vector.shape == (2, 1, 1, 5, 4)

# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
`neurde/solver/finite_volume/amr/register.py`: the flux register of a patch stepped in time.

The coarse cells beside the patch take, in place of the flux they stepped with, the mean
of the fine fluxes through the faces they share with the patch, over the faces and the
patch's steps, each step weighted by its length.
"""

from __future__ import annotations

import torch
from neurde.grid.patch import Patch
from neurde.solver.finite_volume.amr.register import FluxRegister

PATCH = Patch(lo=(4, 4), hi=(8, 8), ratio=2, ghost=2)
CELLS = 12
FINE_CELLS = PATCH.shape[0]


def faces(value: float, cells: int) -> tuple[torch.Tensor, torch.Tensor]:
    """A uniform flux through the ``cells + 1`` faces of axis 0, as each of its two
    cells reads it."""
    flux = torch.full((1, 1, cells + 1, cells), value, dtype=torch.float64)
    return flux, flux


def encoded(label: str, flux: torch.Tensor) -> torch.Tensor:
    """A flux as the coordinates it already is."""
    del label
    return flux


def test_the_fine_flux_is_the_mean_over_the_patches_steps_weighted_by_their_lengths() -> (
    None
):
    register = FluxRegister(PATCH)
    register.record_coarse(0, [faces(1.0, CELLS)])
    register.record_coarse(1, [faces(1.0, CELLS)])
    for axis in (0, 1):
        # transposed for axis 1: a uniform flux is the same either way
        register.record_fine(axis, [faces(2.0, FINE_CELLS)], 1.0)
        register.record_fine(axis, [faces(6.0, FINE_CELLS)], 3.0)
    population = torch.zeros((1, 1, CELLS, CELLS), dtype=torch.float64)
    dt, dx = 0.5, 0.25

    touched = register.reflux(
        {"F": population},
        ("F",),
        dt=dt,
        dx=dx,
        encode_coarse=encoded,
        encode_fine=encoded,
    )

    weighted = (1.0 * 2.0 + 3.0 * 6.0) / 4.0
    below = population[0, 0, PATCH.lo[0] - 1, PATCH.lo[1] : PATCH.hi[1]]
    above = population[0, 0, PATCH.hi[0], PATCH.lo[1] : PATCH.hi[1]]
    torch.testing.assert_close(
        below, torch.full_like(below, (dt / dx) * (1.0 - weighted))
    )
    torch.testing.assert_close(
        above, torch.full_like(above, -(dt / dx) * (1.0 - weighted))
    )
    assert int(touched.sum()) == 4 * (PATCH.hi[0] - PATCH.lo[0])


def test_a_new_step_forgets_the_last_ones_fluxes() -> None:
    register = FluxRegister(PATCH)
    register.record_coarse(0, [faces(1.0, CELLS)])
    register.record_fine(0, [faces(2.0, FINE_CELLS)], 1.0)

    register.begin()

    assert register.coarse == {}
    assert register.fine == {}

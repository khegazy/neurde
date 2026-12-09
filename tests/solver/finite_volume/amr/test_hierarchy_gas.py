# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
A coarse level with a refined patch (`neurde/solver/finite_volume/amr/space.py`), on each
transport that has a face flux to register: the DUGKS face pass and the semi-Lagrangian
flux-form read.

The compressible gas on D2Q16 holds its populations on the nodes of the lattice, so a
transfer moves each population by itself. These are the tests of `test_hierarchy.py` on
that gas: what leaves one level enters the other, the unchanged step on the padded patch
is the fine grid's, and the patch resolves what the coarse level alone does not.
"""

from __future__ import annotations

from unittest import mock

import pytest
import torch
from neurde.fields import Fields
from neurde.grid.patch import Patch
from neurde.grid.transfer import restrict
from tests.support.cases import compose_case
from tests.support.fields import initial_fields
from tests.support.finite_volume_amr import (
    BOX,
    GAS_CASE,
    PATCH,
    RESOLVED_STEPS,
    STEPS,
    TRANSPORTS,
    Levels,
    conserved_totals,
    finite_volume_levels,
    trial_at,
    trial_in,
)
from tests.support.finite_volume_solver import finite_volume_solver
from tests.support.solvers import fresh_solver_for


@pytest.fixture(params=tuple(TRANSPORTS))
def transport(request: pytest.FixtureRequest) -> str:
    return request.param


@pytest.fixture
def built(transport: str) -> Levels:
    return finite_volume_levels(transport=transport)


ROUND_OFF = 1e-11
"""What a total of a thousand cells keeps over thirty steps, relative to its size."""
FRAME = ("density", "velocity", "temperature")


def stepped_totals(built: Levels, steps: int) -> tuple[torch.Tensor, torch.Tensor]:
    """The composite totals (mass, momentum, energy) before and after *steps* steps."""
    hierarchy = built.hierarchy
    with torch.no_grad():
        coarse = built.coarse_fields
        fine = hierarchy.initial_patch(coarse)
        before = torch.stack(conserved_totals(built, coarse, fine))
        for _ in range(steps):
            coarse, fine, accepted = hierarchy.step(coarse, fine)
            assert accepted
        return before, torch.stack(conserved_totals(built, coarse, fine))


def test_the_composite_grid_conserves_mass_momentum_and_energy_over_its_steps(
    built: Levels,
) -> None:
    """What leaves the coarse level enters the patch and the other way round: the totals
    of the coarse cells the patch does not cover and the patch's own do not move in a
    closed box, to round-off."""
    before, after = stepped_totals(built, STEPS)

    torch.testing.assert_close(
        after, before, rtol=0.0, atol=ROUND_OFF * float(before.abs().max())
    )


def test_without_the_flux_register_the_composite_grid_loses_what_the_patch_took(
    built: Levels,
) -> None:
    """The control of the conservation test: with the register's correction removed the
    energy drifts by orders of magnitude more than round-off."""
    nothing = torch.zeros((1, 1, BOX, BOX), dtype=torch.bool)

    with mock.patch.object(built.hierarchy.register, "reflux", return_value=nothing):
        before, after = stepped_totals(built, STEPS)

    assert float((after - before).abs().max()) > 1e-5


def painted(
    fine: Fields, reference: Fields, cut: tuple[slice, ...], keep: tuple[slice, ...]
) -> None:
    """Overwrite the cells of *fine* outside *keep* with the *reference* fine grid's: the
    populations and the observables that go with them."""
    for label in fine.dists:
        padded = reference.dists[label][cut].clone()
        padded[keep] = fine.dists[label][keep]
        fine.dists[label] = padded
    for name in FRAME:
        padded = reference.observables[name][cut].clone()
        padded[keep] = fine.observables[name][keep]
        fine.observables[name] = padded


def window(offset: int) -> tuple[slice, ...]:
    """The fine cells of the padded patch (offset 0) or of its box, in the whole fine
    grid."""
    return (
        slice(None),
        slice(None),
        *(
            slice(PATCH.ratio * low - offset, PATCH.ratio * high + offset)
            for low, high in zip(PATCH.lo, PATCH.hi, strict=True)
        ),
    )


def test_a_patch_given_exact_ghost_cells_steps_like_the_uniform_fine_grid(
    built: Levels,
) -> None:
    """The unchanged step on the padded patch, with an open boundary, reproduces the
    fine grid of the whole box in the patch's cells once the ghost cells hold the fine
    data, and with the semi-Lagrangian read, whose
    sweeps follow one after the other, from one fill of the ghost cells."""
    hierarchy = built.hierarchy
    reference = built.reference_fields
    cut, inner = window(PATCH.ghost), window(0)
    inside = (
        slice(None),
        slice(None),
        *(slice(PATCH.ghost, PATCH.ghost + n) for n in PATCH.interior),
    )
    dt = 0.05
    with torch.no_grad():
        fine = hierarchy.initial_patch(built.coarse_fields)
        painted(
            fine, reference, cut, (slice(None), slice(None), slice(0, 0), slice(0, 0))
        )
        for _ in range(3):
            painted(fine, reference, cut, inside)
            hierarchy.refresh(built.fine, fine)
            fine = trial_at(built.fine, fine, dt)
            reference = trial_at(built.reference, reference, dt)

            for name in FRAME:
                torch.testing.assert_close(
                    fine.observables[name][inside],
                    reference.observables[name][inner],
                    rtol=0.0,
                    atol=1e-12,
                )


def test_the_patch_resolves_what_the_coarse_level_alone_does_not(
    transport: str,
) -> None:
    """
    A flow of five periods in the box, a wavelength of six coarse cells, started from
    the fine grid's data: the coarse level alone drifts from it, and the composite holds
    it in the patch's core, away from the interface band, where the ghost cells are
    interpolated.

    (A flow
    the coarse level resolves is not better for a patch with the semi-Lagrangian read: its
    fifth-order step leaves the second-order interpolation of the ghost cells the larger error.)
    """
    built = finite_volume_levels(transport=transport, modes=5)
    hierarchy = built.hierarchy
    overrides = (
        *TRANSPORTS[transport],
        f"case.discretization.spatial.grid=[{BOX},{BOX}]",
        f"case.discretization.spatial.length=[{float(BOX)},{float(BOX)}]",
    )
    alone_host = fresh_solver_for(GAS_CASE, *overrides)
    alone_solver = finite_volume_solver(alone_host)
    initial_fields(compose_case(GAS_CASE, overrides), alone_host)
    with torch.no_grad():
        reference = built.reference_fields
        coarse = built.coarse_fields
        coordinates = {
            label: restrict(fine, PATCH.ratio, 2)
            for label, fine in hierarchy.fine_space.encode(reference).items()
        }
        hierarchy.coarse_space.decode(coarse, coordinates, None)
        hierarchy.refresh(built.coarse, coarse)
        alone = coarse.clone()
        fine = hierarchy.initial_patch(coarse)
        painted(
            fine,
            reference,
            window(PATCH.ghost),
            (slice(None), slice(None), slice(0, 0), slice(0, 0)),
        )
        hierarchy.refresh(built.fine, fine)

        for _ in range(RESOLVED_STEPS):
            coarse, fine, accepted = hierarchy.step(coarse, fine)
            assert accepted
            dt = float(coarse.observables["dt"])
            reference = trial_in(built.reference, reference, dt, PATCH.ratio)
            alone = trial_at(alone_solver, alone, dt)

    core = (
        slice(None),
        slice(None),
        *(
            slice(low + 4, high - 4)
            for low, high in zip(PATCH.lo, PATCH.hi, strict=True)
        ),
    )
    errors = {}
    for name in ("density", "velocity", "temperature"):
        truth = restrict(reference.observables[name], PATCH.ratio, 2)[core]
        errors[name] = (
            float((coarse.observables[name][core] - truth).abs().max()),
            float((alone.observables[name][core] - truth).abs().max()),
        )

    assert all(composite < 0.5 * alone for composite, alone in errors.values()), errors


def test_a_patch_with_fewer_ghost_cells_than_the_transport_reads_is_refused(
    transport: str,
) -> None:
    """The unchanged step on the padded patch is a larger grid's only where every face it reads
    has its cells: a reconstruction of radius two reads three either side of a face."""
    built = finite_volume_levels(
        Patch(lo=(8, 8), hi=(24, 24), ratio=2, ghost=2), transport=transport
    )

    with pytest.raises(ValueError, match="fewer than the 3"):
        built.hierarchy  # noqa: B018 - built on first use


def test_a_jump_across_the_patch_leaves_the_ghost_cells_realizable_and_the_steps_accepted(
    built: Levels,
) -> None:
    """Interpolated moments of a state with a density ratio of eight and a temperature step: a
    limited slope keeps each moment inside its neighbours' range, so the observables of a ghost
    cell are a state of the gas, and the patch steps on, with a positive density and
    temperature (the gas cools below its initial range as the jump relaxes). The coarse
    level starts on the equilibrium of the jump: each population is interpolated by
    itself, and the non-equilibrium part of a consistent start at a jump of
    this size leaves the sum of them 1.3 % under the coarse range (a property of every step
    of a refined run after the first, not of the start)."""
    hierarchy = built.hierarchy
    solver = built.coarse
    dtype = solver.numeric.dtype
    theta = solver.lattice.reference_temperature
    axis = torch.arange(BOX, dtype=dtype) + 0.5
    x, _ = torch.meshgrid(axis, axis, indexing="ij")
    left = (x < BOX / 2).reshape(1, 1, BOX, BOX)
    with torch.no_grad():
        coarse = solver.seed_populations_from_observables(
            solver.initialize_from_primitives(
                {
                    "density": torch.where(left, 1.0, 0.125).to(dtype),
                    "velocity": torch.zeros((1, 2, BOX, BOX), dtype=dtype),
                    "temperature": theta * torch.where(left, 1.0, 0.8).to(dtype),
                }
            ),
            settle=False,
        )
        fine = hierarchy.initial_patch(coarse)
        assert float(fine.observables["density"].min()) >= 0.125 - 1e-12
        assert float(fine.observables["temperature"].min()) >= 0.8 * theta - 1e-12
        for _ in range(15):
            coarse, fine, accepted = hierarchy.step(coarse, fine)
            assert accepted

    for carrier in (coarse, fine):
        assert float(carrier.observables["density"].min()) > 0.0
        assert float(carrier.observables["temperature"].min()) > 0.0
        assert bool(torch.isfinite(carrier.observables["velocity"]).all())

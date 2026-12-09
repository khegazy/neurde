# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
A semi-Lagrangian step of more than one cell in the fixed gauge
(`neurde/solver/finite_volume/transport/flux_read.py`, ``FluxRead.cells_swept``).

The weakly compressible fluid holds one population on the integer links of D2Q9. A node
with velocity ``c`` sweeps ``c dt / dx`` cells in a step, and ``dt`` is ``cfl dx / c_max``.
So at ``cfl = 2`` every node moves two cells or none, the step is an exact shift, and the
reference is ``torch.roll``. At a fractional ``cfl`` a wave that is the cell average of a
sinusoid moves by the shift to the order of the reconstruction. What is pinned: the shift,
the books of every node, the refusals of what a sweep of several cells does not do yet, the
decay rate of a shear wave, which a large step keeps, and the amplitude that the start-up of
the collision costs it.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch
from neurde.solver.finite_volume.solver import FiniteVolumeSolver
from neurde.solver.finite_volume.transport import SemiLagrangianTransport
from tests.support.assertions import narrow
from tests.support.cases import compose_case
from tests.support.fields import initial_fields
from tests.support.finite_volume_solver import edges_of, finite_volume_solver
from tests.support.solvers import build_finite_volume, solver_default_dtype

CASE = "testing/finite_volume_weakly_compressible_2d"
BOX = 32


def sweeping(cfl: float, *overrides: str) -> FiniteVolumeSolver:
    """The case on the semi-Lagrangian transport, with the CFL number *cfl*."""
    args = [
        "~case.solver.transport",
        f"case.solver.cfl={cfl}",
        "++case.solver.transport={type: semi_lagrangian, reconstruction: mp5}",
        *overrides,
    ]
    return finite_volume_solver(build_finite_volume(compose_case(CASE, args)))


def flux_read_of(solver: FiniteVolumeSolver):
    return narrow(solver.transport, SemiLagrangianTransport).flux_read


def one_step_of(
    solver: FiniteVolumeSolver, populations: torch.Tensor, cfl: float
) -> tuple[torch.Tensor, torch.Tensor]:
    """The populations after the flux read of one step of *cfl* cells at the fastest
    node, and the shift in cells of each node along each axis."""
    fields = initial_fields(compose_case(CASE), solver)
    fields.dists["ft"] = populations.clone()
    spacing = torch.tensor(solver.context.grid.spacings, dtype=populations.dtype)
    nodes = solver.kinetics.population_velocities(
        fields.observables["velocity"], fields.observables["temperature"]
    )["ft"][0, :, : len(spacing), 0, 0]
    dt = cfl * float((spacing / nodes.abs().amax(dim=0)).min())
    edges = edges_of(solver, fields, radius=flux_read_of(solver).reach)
    flux_read_of(solver).advect(fields, dt, edges)
    return fields.dists["ft"], nodes * dt / spacing


@pytest.mark.parametrize("cfl", [2.0, 3.0])
def test_a_step_of_whole_cells_shifts_every_node_by_them_exactly(cfl: float) -> None:
    """On the integer links of D2Q9 the nodes at ``cfl`` cells sweep ``cfl`` cells, so the
    flux read is the shift of LBM streaming, ``cfl`` cells at a time, along each axis in
    turn: the populations are those of ``torch.roll`` to roundoff."""
    solver = sweeping(cfl)
    assert flux_read_of(solver).cells_swept == math.ceil(cfl)
    with torch.no_grad(), solver_default_dtype(solver):
        generator = torch.Generator().manual_seed(11)
        before = 0.5 + torch.rand(
            (1, solver.lattice.Q, BOX, BOX), generator=generator, dtype=torch.float64
        ).to(solver.numeric.dtype)

        after, shifts = one_step_of(solver, before, cfl)

    assert torch.allclose(shifts, shifts.round(), atol=1e-12)
    assert bool((shifts.abs() == cfl).any())
    expected = torch.stack(
        [
            before[:, node].roll(
                shifts=(int(shifts[node, 0].round()), int(shifts[node, 1].round())),
                dims=(-2, -1),
            )
            for node in range(solver.lattice.Q)
        ],
        dim=1,
    )
    torch.testing.assert_close(after, expected, rtol=1e-12, atol=1e-13)


def test_a_wave_moves_by_the_fractional_sweep_and_every_node_keeps_its_books() -> None:
    """A sinusoid in the cell averages, the same for every node, moves along ``x`` by
    the ``2.6`` cells of the fast nodes and by none for the nodes at rest: the
    reconstruction gives the shift to its order, and the sum of every node over the box
    is the one it started with to roundoff, because every face has one flux."""
    cfl, amplitude = 2.6, 0.1
    solver = sweeping(cfl)
    cells = torch.arange(BOX, dtype=torch.float64) + 0.5
    average = math.sin(math.pi / BOX) / (math.pi / BOX)

    def wave(shift: float) -> torch.Tensor:
        return 1.0 + amplitude * average * torch.sin(
            2.0 * math.pi * (cells - shift) / BOX
        )

    with torch.no_grad(), solver_default_dtype(solver):
        before = (
            wave(0.0)
            .reshape(1, 1, BOX, 1)
            .expand(1, solver.lattice.Q, BOX, BOX)
            .clone()
            .to(solver.numeric.dtype)
        )
        after, shifts = one_step_of(solver, before, cfl)

    assert float(shifts[:, 0].abs().max()) == pytest.approx(cfl, abs=1e-12)
    for node in range(solver.lattice.Q):
        torch.testing.assert_close(
            after[0, node, :, 3].to(torch.float64),
            wave(float(shifts[node, 0])),
            rtol=0.0,
            atol=2e-6,
        )
        torch.testing.assert_close(
            after[0, node].sum(), before[0, node].sum(), rtol=1e-12, atol=0.0
        )


def test_a_step_of_one_cell_reads_one_donor_cell() -> None:
    read = flux_read_of(sweeping(1.0))

    assert read.cells_swept == 1
    assert read.reach == read.reconstruction.radius + 1


def test_the_reach_of_the_flux_read_grows_by_the_cells_that_a_node_crosses() -> None:
    read = flux_read_of(sweeping(2.5))

    assert read.cells_swept == 3
    assert read.reach == read.reconstruction.radius + 3


def test_a_sweep_of_several_cells_is_refused_where_the_read_does_not_do_it_yet() -> (
    None
):
    with pytest.raises(ValueError, match="K3 limiter"):
        sweeping(
            1.5,
            "++case.solver.transport.limiter=k3_tvd",
            "++case.solver.transport.reconstruction=parabolic3",
        )
    with pytest.raises(ValueError, match="tanh step"):
        sweeping(1.5, "++case.solver.transport.reconstruction=teno5thinc")


def shear_amplitude(
    cfl: float, time: float, *, equilibrium: bool = False
) -> tuple[float, float]:
    """
    The amplitude of the Taylor-Green seed after *time* (in cells over the fastest node,
    so that every ``cfl`` takes whole steps), and the exact amplitude ``exp(-2 nu k^2
    t)``.

    The seed is the consistent start, or the equilibrium of the observables.
    """
    solver = sweeping(cfl)
    with torch.no_grad(), solver_default_dtype(solver):
        fields = initial_fields(compose_case(CASE), solver, equilibrium=equilibrium)
        seed = fields.observables["velocity"].clone()
        final = solver(fields, pred_length=round(time / cfl), save_results=False)
    viscosity = solver.physics.kinematic_viscosity_lattice
    assert viscosity is not None
    elapsed = float(final.observables["time"].flatten()[0])
    amplitude = float(
        (final.observables["velocity"] * seed).sum() / (seed * seed).sum()
    )
    return amplitude, math.exp(
        -2.0 * float(viscosity) * (2.0 * math.pi / BOX) ** 2 * elapsed
    )


@pytest.mark.parametrize("cfl", [0.5, 1.0, 2.0, 2.5, 3.0])
def test_the_decay_rate_of_a_shear_wave_does_not_depend_on_the_step(cfl: float) -> None:
    """
    The rate between two times is ``nu k^2`` to 0.6 % at every CFL number from 0.5 to 3.

    The 0.4 % that it exceeds ``nu k^2`` by is the lattice's and the same at every step, so
    the transport and the collision add no error to the rate of a large step.
    """
    first, exact_first = shear_amplitude(cfl, 30.0)
    last, exact_last = shear_amplitude(cfl, 60.0)

    assert (last / first) / (exact_last / exact_first) == pytest.approx(1.0, abs=6e-3)


@pytest.mark.parametrize("cfl", [1.0, 2.0, 2.5])
def test_the_amplitude_a_large_step_loses_is_the_collision_start_up_the_linear_map_gives(
    cfl: float,
) -> None:
    """
    A wave seeded in equilibrium falls short of ``exp(-2 nu k^2 t)`` by a factor that
    grows with the step (2 % at ``cfl = 2``, 3.6 % at ``2.5``) and stays the same as
    time goes on.

    It is the share of the seed on the shear mode of the collide-and-stream map,
    which a step longer than the relaxation time lowers, and not an error of the
    transport: the 9 by 9 map of one Fourier mode gives the amplitude of the solver to
    5e-4, with the shift of each node exact.
    """
    solver = sweeping(cfl)
    nodes = solver.kinetics.population_velocities(
        torch.zeros(1, 2, 1, 1, dtype=torch.float64),
        torch.ones(1, 1, 1, 1, dtype=torch.float64),
    )["ft"][0, :, :2, 0, 0].numpy()
    weights = solver.lattice.static_weights.numpy().reshape(-1)
    theta = float(solver.lattice.reference_temperature)
    viscosity = solver.physics.kinematic_viscosity_lattice
    assert viscosity is not None
    nu = float(viscosity)
    tau = nu / theta
    wavenumber = np.array([2.0 * math.pi / BOX] * 2)
    shear = np.array([1.0, -1.0]) / math.sqrt(2.0)
    relax = (cfl / tau) / (1.0 + cfl / (2.0 * tau))
    equilibrium = weights[:, None] * (np.ones((1, 9)) + nodes @ nodes.T / theta)
    step = np.diag(np.exp(-1j * (nodes @ wavenumber) * cfl)) @ (
        (1.0 - relax) * np.eye(9) + relax * equilibrium
    )
    populations = weights * (nodes @ shear) / theta
    start = (nodes @ shear) @ populations
    steps = round(60.0 / cfl)
    for _ in range(steps):
        populations = step @ populations
    predicted = abs((nodes @ shear) @ populations / start) / math.exp(
        -nu * float(wavenumber @ wavenumber) * steps * cfl
    )

    amplitude, exact = shear_amplitude(cfl, 60.0, equilibrium=True)

    assert predicted < 1.0 - 1e-3, "the effect must be larger than the tolerance"
    assert amplitude / exact == pytest.approx(predicted, abs=5e-4)

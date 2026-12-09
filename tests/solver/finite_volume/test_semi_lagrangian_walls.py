# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Walls of the semi-Lagrangian finite-volume transport (`neurde/solver/finite_volume/boundaries/walls.py`,
`GhostWalls.ghost_moments`): a solid cell a window reads holds the raw moments of the
ghost cell of the wall, and the read goes on as it does past any other cell.

What is pinned: which cell each solid cell the window reaches reflects (a pure function of
the mask), that a gas at rest stays at rest, that a flat no-slip wall puts the no-slip at
the face and holds the mass, that a flow past a staircase cylinder keeps its mass to the
order the corners allow, and what is refused.
"""

from __future__ import annotations

import math
from unittest.mock import patch

import pytest
import torch
from neurde.initialization.context import InitializeContext
from neurde.initialization.loader import stage_boundary
from neurde.simulation.rollout_results import forecast_on
from neurde.solver.finite_volume.boundaries.state import BoundaryState
from neurde.solver.finite_volume.boundaries.walls import mirror_sources
from neurde.solver.finite_volume.populations.frames import entries_populations
from neurde.solver.finite_volume.transport.ghosts import DomainEdges, Neighbours
from neurde.solver.finite_volume.transport.semi_lagrangian import (
    SemiLagrangianTransport,
)
from tests.support.cases import compose_case
from tests.support.finite_volume_solver import (
    edges_of,
    finite_volume_solver,
    invoke_step,
)
from tests.support.solvers import build_finite_volume, solver_default_dtype, solver_for

READ = [
    "~case.solver.transport",
    "++case.solver.transport={type: semi_lagrangian}",
    "++case.solver.cfl=0.5",
]
"""The case's face-flux transport replaced by the semi-Lagrangian one."""

NOSLIP = "{type: solid_wall, reconstruction: grad, thermal: adiabatic}"
ISOTHERMAL = "{type: solid_wall, reconstruction: grad, thermal: isothermal, wall_temperature: 1.0}"
DX = 1.0 / 64


def cylinder(wall: str = NOSLIP, *, height: float = 0.25) -> str:
    return (
        "{kind: Cylinder, enforcement: link_wall, control_id: body, "
        f"center: [0.5, {height}], radius: 0.12, wall: {wall}}}"
    )


def walled_run(
    obstacles: list[str],
    *,
    grid: tuple[int, int],
    length: tuple[float, float],
    steps: int,
    mu: float,
    transport: list[str] = READ,
):
    return compose_case(
        "testing/finite_volume_2d_uniform",
        [
            f"++case.obstacles=[{', '.join(obstacles)}]",
            f"case.discretization.spatial.grid={list(grid)}",
            f"case.discretization.spatial.length={list(length)}",
            f"++case.discretization.temporal.grid={steps}",
            f"case.physics.parameters.dynamic_viscosity={mu}",
            *transport,
        ],
    )


def walled_start(run_cfg, observables: dict[str, torch.Tensor]):
    """``(solver, fields)`` of *run_cfg* at its start from *observables*, with the boundary
    the case stages."""
    solver = build_finite_volume(run_cfg)
    solver = finite_volume_solver(solver)
    assert solver.obstacles.walls is not None
    with solver_default_dtype(solver), torch.no_grad():
        fields = solver.initialize_from_primitives(observables)
        stage_boundary(fields, InitializeContext.from_run(run_cfg), solver=solver)
        fields = solver.seed_populations_from_observables(fields)
    return solver, fields


def stepped(run_cfg, observables: dict[str, torch.Tensor], steps: int):
    """``(recorded observables, solver)`` after *steps* from *observables*, with the
    boundary the case stages."""
    solver, fields = walled_start(run_cfg, observables)
    with solver_default_dtype(solver), torch.no_grad():
        forecast = solver(fields, pred_length=steps, save_results=False)
        recorded = forecast_on(forecast)[1]
    return recorded, solver


def uniform(nx: int, ny: int, *, u: float = 0.0) -> dict[str, torch.Tensor]:
    ones = torch.ones(1, 1, nx, ny, dtype=torch.float64)
    velocity = torch.zeros(1, 2, nx, ny, dtype=torch.float64)
    velocity[:, 0] = u
    return {"density": ones, "velocity": velocity, "temperature": ones.clone()}


# ------------------------------------------------------------- the mirrored cells


def mirrored(solid: torch.Tensor, radius: int) -> dict[int, int]:
    dst, src = mirror_sources(solid, radius)
    return dict(zip(dst.tolist(), src.tolist(), strict=True))


def test_a_solid_cell_reflects_the_cell_the_face_puts_at_its_distance() -> None:
    """On a line a cell ``d`` from the fluid, the face ``d - 1/2`` from it, reflects the
    cell ``2 d - 1`` past the face: 1, 3 and 5 cells from the fluid on that side."""
    solid = torch.zeros(16, dtype=torch.bool)
    solid[6:12] = True

    pairs = mirrored(solid, radius=3)

    assert pairs == {6: 5, 7: 4, 8: 3, 9: 14, 10: 13, 11: 12}


def test_a_cell_whose_reflection_is_solid_takes_the_nearest_fluid_cell() -> None:
    """A solid of two cells, one fluid cell wide gap: the reflection of the second cell
    would be the next solid."""
    solid = torch.zeros(12, dtype=torch.bool)
    solid[4:6] = True
    solid[7:9] = True

    pairs = mirrored(solid, radius=2)

    assert pairs[5] == 6 and pairs[7] == 6
    assert pairs[4] == 3 and pairs[8] == 9


def test_the_cells_a_window_cannot_reach_are_left_out() -> None:
    solid = torch.zeros(12, 12, dtype=torch.bool)
    solid[2:10, 2:10] = True

    dst, src = mirror_sources(solid, 2)

    reached = torch.zeros_like(solid)
    reached.view(-1)[dst] = True
    assert reached.sum() == 8 * 8 - 4 * 4
    assert not bool(solid.view(-1)[src].any())


def test_a_cell_with_fluid_only_on_a_diagonal_reflects_the_nearest_fluid_cell() -> None:
    """The cell diagonal to a lone fluid cell has fluid on none of its axes: it reflects
    the cell in its box, as do the four beside it by the axis rule."""
    solid = torch.ones(8, 8, dtype=torch.bool)
    solid[3, 3] = False

    pairs = mirrored(solid, radius=1)

    assert len(pairs) == 8
    assert set(pairs.values()) == {3 * 8 + 3}


# ------------------------------------------------------------------- the flows


@pytest.mark.parametrize("wall", [NOSLIP, ISOTHERMAL], ids=["adiabatic", "isothermal"])
def test_a_gas_at_rest_beside_a_wall_stays_at_rest(wall: str) -> None:
    """
    The reflection of a uniform gas is that gas (the wall at the gas's temperature):

    no step moves it, to rounding.
    """
    run_cfg = walled_run(
        [cylinder(wall)],
        grid=(64, 32),
        length=(1.0, 0.5),
        steps=10,
        mu=0.002,
    )

    recorded, solver = stepped(run_cfg, uniform(64, 32), 10)

    fluid = ~solver.obstacles.walls.solid
    assert float(recorded["velocity"][0].abs()[:, fluid].max()) < 1e-12
    assert float((recorded["density"][0, 0][fluid] - 1.0).abs().max()) < 1e-12


NX_CHANNEL, NY_CHANNEL, WALL_ROWS = 8, 32, 4


def channel_rate(
    *, mu: float, steps: tuple[int, int], transport: list[str] = READ
) -> tuple[float, float, float]:
    """``(rate, H, fluid mass)`` of ``sin(pi y / H)`` between two no-slip walls,
    measured between two runs of *steps* from the same start."""
    bottom = (
        f"{{kind: Box, enforcement: link_wall, control_id: bottom, low: [0, 0], "
        f"high: [{(NX_CHANNEL - 1) * DX}, {(WALL_ROWS - 1) * DX}], wall: {NOSLIP}}}"
    )
    top = (
        f"{{kind: Box, enforcement: link_wall, control_id: top, "
        f"low: [0, {(NY_CHANNEL - WALL_ROWS) * DX}], "
        f"high: [{(NX_CHANNEL - 1) * DX}, {(NY_CHANNEL - 1) * DX}], wall: {NOSLIP}}}"
    )
    height = (NY_CHANNEL - 2 * WALL_ROWS) * DX
    rows = torch.arange(NY_CHANNEL, dtype=torch.float64)
    fluid_rows = (rows >= WALL_ROWS) & (rows < NY_CHANNEL - WALL_ROWS)
    shape = torch.where(
        fluid_rows,
        torch.sin(math.pi * (rows - WALL_ROWS + 0.5) * DX / height),
        torch.zeros_like(rows),
    )
    amplitudes: list[tuple[float, float]] = []
    mass = 0.0
    for count in steps:
        run_cfg = walled_run(
            [bottom, top],
            grid=(NX_CHANNEL, NY_CHANNEL),
            length=(NX_CHANNEL * DX, NY_CHANNEL * DX),
            steps=count,
            mu=mu,
            transport=transport,
        )
        observables = uniform(NX_CHANNEL, NY_CHANNEL)
        observables["velocity"][:, 0] = 0.05 * shape.view(1, NY_CHANNEL).expand(
            NX_CHANNEL, NY_CHANNEL
        )
        recorded, solver = stepped(run_cfg, observables, count)
        profile = recorded["velocity"][0, 0].mean(dim=0)
        amplitudes.append(
            (float(recorded["time"]), float((profile * shape).sum() / (shape**2).sum()))
        )
        mass = float(recorded["density"][0, 0][:, fluid_rows].sum())
    (t1, a1), (t2, a2) = amplitudes
    return -math.log(a2 / a1) / (t2 - t1), height, mass


@pytest.mark.slow
def test_a_no_slip_channel_decays_its_mode_at_the_viscosity_and_keeps_its_mass() -> (
    None
):
    """
    ``u_x = U sin(pi y / H)`` between two no-slip walls decays at ``nu (pi / H)^2``:

    the wall is at the face (``H`` is the fluid rows), and a flat wall's reflection is
    exact, so no mass crosses it.
    """
    mu = 0.004

    rate, height, mass = channel_rate(mu=mu, steps=(100, 400))

    assert rate == pytest.approx(mu * (math.pi / height) ** 2, rel=0.05)
    assert mass == pytest.approx(NX_CHANNEL * (NY_CHANNEL - 2 * WALL_ROWS), abs=1e-9)


@pytest.mark.slow
def test_a_flow_past_a_staircase_cylinder_keeps_its_mass_to_the_corners() -> None:
    """A Mach 0.34 flow past a staircase cylinder: the ghost cells a diagonal of a
    corner reads are not mirror images of each other, so the stencil of a wall face past
    a corner does not make it impermeable by itself (a read at the departure points lost
    1e-4 of the mass in 120 steps); the mass flux of a wall face is taken out of the
    flux, and the books are held to rounding like the face-flux wall's."""
    run_cfg = walled_run(
        [cylinder()],
        grid=(64, 32),
        length=(1.0, 0.5),
        steps=120,
        mu=0.002,
    )

    recorded, solver = stepped(run_cfg, uniform(64, 32, u=0.4), 120)

    fluid = ~solver.obstacles.walls.solid
    density = recorded["density"][0, 0][fluid]
    assert abs(float(density.mean()) - 1.0) < 1e-12
    assert float(recorded["velocity"][0].norm(dim=0)[fluid].max()) > 0.4


def test_a_flow_past_a_cylinder_on_the_axis_of_a_box_is_symmetric_about_it() -> None:
    """
    The cylinder is centred on the middle of the box (``16 dx`` of 32 rows) and the stream
    is along it:

    the step, which sweeps one axis after the other with a wall on each side, is its own
    mirror image about that line.
    """
    run_cfg = walled_run(
        [cylinder(height=16 * DX)],
        grid=(64, 32),
        length=(1.0, 0.5),
        steps=60,
        mu=0.002,
        transport=READ,
    )

    recorded, _ = stepped(run_cfg, uniform(64, 32, u=0.4), 60)

    density = recorded["density"][0, 0]
    torch.testing.assert_close(density, density.flip(-1), rtol=0.0, atol=1e-11)
    streamwise, across = recorded["velocity"][0, 0], recorded["velocity"][0, 1]
    torch.testing.assert_close(streamwise, streamwise.flip(-1), rtol=0.0, atol=1e-11)
    torch.testing.assert_close(across, -across.flip(-1), rtol=0.0, atol=1e-11)


def slab_channel(steps: int, *, nx: int = 48, ny: int = 24):
    """A box of *nx* by *ny* cells whose first four and last four rows are no-slip
    walls: the channel between them has no wall at a periodic face, where a wall has no
    ghost cell across it."""
    slabs = [
        f"{{kind: Box, enforcement: link_wall, control_id: {name}, low: [0, {low * DX}], "
        f"high: [{(nx - 1) * DX}, {high * DX}], wall: {NOSLIP}}}"
        for name, low, high in (("bottom", 0, 3), ("top", ny - 4, ny - 1))
    ]
    return walled_run(
        slabs,
        grid=(nx, ny),
        length=(nx * DX, ny * DX),
        steps=steps,
        mu=0.002,
        transport=READ,
    )


def blast_beside_a_wall(*, limited: bool, steps: int):
    """The accepted steps of a hot gas beside a cold one (a pressure ratio of 1e2) in a
    channel between two no-slip walls, on the flux read; ``(accepted, fields,
    solver)``."""
    nx, ny = 48, 24
    observables = uniform(nx, ny)
    observables["density"][..., nx // 2 :, :] = 2e-2
    observables["temperature"][..., nx // 2 :, :] = 0.5
    solver, fields = walled_start(slab_channel(steps), observables)
    assert isinstance(solver.transport, SemiLagrangianTransport)
    assert solver.transport.flux_read is not None
    if not limited:
        solver.transport.flux_read.limiter = None
    with solver_default_dtype(solver), torch.no_grad():
        for step in range(steps):
            fields, accepted = invoke_step(solver, fields)
            if not accepted:
                return step, fields, solver
    return steps, fields, solver


def test_a_blast_beside_a_wall_is_limited_against_the_mirror_image_and_keeps_its_books() -> (
    None
):
    """A hot gas beside a cold one at a pressure ratio of 1e2 in a channel between two walls:
    the unlimited read is refused within a few steps; the limited one takes 60, its first-order
    flux through a wall face is the one against the mirror image of the fluid cell (no mass and
    no energy through it), the mass of the gas is what it was to roundoff and
    its total energy to 1 %."""
    refused_at, _, _ = blast_beside_a_wall(limited=False, steps=60)
    assert refused_at < 10

    accepted, fields, solver = blast_beside_a_wall(limited=True, steps=60)
    assert accepted == 60
    assert solver.obstacles.walls is not None
    fluid = ~solver.obstacles.walls.solid
    observables = fields.observables
    limiter = solver.transport.flux_read.limiter
    assert limiter is not None
    nodes = solver.kinetics.population_velocities(
        observables["velocity"], observables["temperature"]
    )
    conserved = limiter.moments_of(
        solver.kinetics.populations.subset(fields.dists), nodes
    )
    energy = conserved["energy_density"]
    cv = solver.physics.physics_parameters.Cv.item()
    hot, cold = int(fluid[:24].sum()), int(fluid[24:].sum())
    initial_mass = hot + 2e-2 * cold
    initial_energy = cv * (hot + 2e-2 * 0.5 * cold)
    assert float(observables["density"][0, 0][fluid].sum()) == pytest.approx(
        initial_mass, rel=1e-11
    )
    assert float(energy[0, 0][fluid].sum()) == pytest.approx(initial_energy, rel=1e-2)


def test_a_wall_is_read_as_a_wall() -> None:
    """Without its ghost cells the stencil reads the rest state of the solid and the gas
    goes through the obstacle."""
    run_cfg = walled_run(
        [cylinder()], grid=(64, 32), length=(1.0, 0.5), steps=30, mu=0.002
    )
    walled, _ = stepped(run_cfg, uniform(64, 32, u=0.4), 30)

    solver = build_finite_volume(run_cfg)
    solver = finite_volume_solver(solver)
    assert solver.obstacles.walls is not None
    with (
        patch.object(
            solver.obstacles.walls,
            "ghost_moments",
            lambda state, moments, frames, *, radius: moments,
        ),
        solver_default_dtype(solver),
        torch.no_grad(),
    ):
        fields = solver.initialize_from_primitives(uniform(64, 32, u=0.4))
        stage_boundary(fields, InitializeContext.from_run(run_cfg), solver=solver)
        fields = solver.seed_populations_from_observables(fields)
        bare = forecast_on(solver(fields, pred_length=30, save_results=False))[1]

    fluid = ~solver.obstacles.walls.solid
    difference = walled["velocity"][0, 0] - bare["velocity"][0, 0]
    assert float(difference.abs()[fluid].max()) > 0.05


def test_a_fluid_cell_beside_a_wall_has_the_ghost_of_the_wall_for_a_neighbour() -> None:
    """What a split flux reads as the other side of a wall face: the reflection of the
    cell itself (no slip: the velocity reversed, the wall's temperature at the face), and
    the cell beyond a fluid face is left as it is."""
    run_cfg = walled_run(
        [cylinder(ISOTHERMAL)], grid=(64, 32), length=(1.0, 0.5), steps=2, mu=0.002
    )
    solver = finite_volume_solver(build_finite_volume(run_cfg))
    walls = solver.obstacles.walls
    assert walls is not None
    dtype = solver.numeric.dtype
    observables = {
        "density": 1.3 * torch.ones(1, 1, 64, 32, dtype=dtype),
        "velocity": torch.tensor([0.4, -0.2], dtype=dtype)
        .view(1, 2, 1, 1)
        .expand(1, 2, 64, 32),
        "temperature": 0.8 * torch.ones(1, 1, 64, 32, dtype=dtype),
    }

    beyond = walls.ghost_neighbours(
        observables, 0, Neighbours.wrapped(observables, 0), periodic=True
    )

    solid = walls.solid
    behind = solid.roll(1, 0) & ~solid  # fluid cells whose lower neighbour is solid
    ahead = solid.roll(-1, 0) & ~solid
    for faces, side in ((behind, beyond.lower), (ahead, beyond.upper)):
        assert bool(faces.any())
        torch.testing.assert_close(
            side["velocity"][0, :, faces], -observables["velocity"][0, :, faces]
        )
        torch.testing.assert_close(
            side["temperature"][0, 0, faces],
            torch.full_like(side["temperature"][0, 0, faces], 2.0 * 1.0 - 0.8),
        )
        torch.testing.assert_close(
            side["density"][0, 0, faces],
            1.3
            * torch.sqrt(torch.tensor(0.8 / 1.2, dtype=dtype))
            * torch.ones_like(side["density"][0, 0, faces]),
        )
    fluid_beyond = ~(behind | ahead | solid)
    torch.testing.assert_close(
        beyond.lower["velocity"][0, :, fluid_beyond],
        observables["velocity"][0, :, fluid_beyond],
    )


def test_a_neighbour_across_the_domain_is_not_a_wall_of_the_far_side() -> None:
    """A wall obstacle on the high face of an axis that is not periodic is not the cell below
    the low face: the cell next to the domain edge keeps its boundary condition's
    neighbour there, and a periodic axis, which does wrap, reads the wall."""
    top = (
        f"{{kind: Box, enforcement: link_wall, control_id: top, low: [0, {28 * DX}], "
        f"high: [{31 * DX}, {31 * DX}], wall: {NOSLIP}}}"
    )
    run_cfg = walled_run(
        [top], grid=(32, 32), length=(32 * DX, 32 * DX), steps=2, mu=0.002
    )
    solver = finite_volume_solver(build_finite_volume(run_cfg))
    walls = solver.obstacles.walls
    assert walls is not None
    dtype = solver.numeric.dtype
    observables = {
        "density": torch.ones(1, 1, 32, 32, dtype=dtype),
        "velocity": 0.3 * torch.ones(1, 2, 32, 32, dtype=dtype),
        "temperature": torch.ones(1, 1, 32, 32, dtype=dtype),
    }
    wrapped = Neighbours.wrapped(observables, 1)

    closed = walls.ghost_neighbours(observables, 1, wrapped, periodic=False)
    periodic = walls.ghost_neighbours(observables, 1, wrapped, periodic=True)

    # the cells of the bottom row have the top wall, wrapped, for their lower neighbour
    assert float(closed.lower["velocity"][0, 1, :, 0].min()) == pytest.approx(0.3)
    assert float(periodic.lower["velocity"][0, 1, :, 0].max()) == pytest.approx(-0.3)


def test_the_domain_edges_of_a_step_hand_a_wall_to_the_faces() -> None:
    """The neighbours a split flux reads (the cells that cannot be read by the window)
    come from the step's edges, and with the run's walls a solid neighbour is the ghost
    of the wall."""
    run_cfg = walled_run(
        [cylinder()], grid=(64, 32), length=(1.0, 0.5), steps=1, mu=0.002
    )
    solver = finite_volume_solver(build_finite_volume(run_cfg))
    walls = solver.obstacles.walls
    assert walls is not None
    dtype = solver.numeric.dtype
    observables = {
        "density": torch.ones(1, 1, 64, 32, dtype=dtype),
        "velocity": 0.4 * torch.ones(1, 2, 64, 32, dtype=dtype),
        "temperature": torch.ones(1, 1, 64, 32, dtype=dtype),
    }

    def neighbours(with_walls: bool) -> Neighbours:
        return DomainEdges.build(
            kinetics=solver.kinetics,
            frames=solver.frames,
            grid=solver.context.grid,
            boundary=BoundaryState(),
            radius=2,
            time=torch.zeros(1, dtype=dtype),
            dt=0.0,
            walls=walls if with_walls else None,
        ).neighbours(observables, 1)

    behind = walls.solid.roll(1, 1) & ~walls.solid
    assert float(neighbours(True).lower["velocity"][0, 1][behind].max()) < 0.0
    assert float(neighbours(False).lower["velocity"][0, 1][behind].min()) > 0.0


# ------------------------------------------------------- the flux read at a wall


def test_the_ghost_of_an_adiabatic_wall_is_the_mirror_image_of_its_cell_at_every_order() -> (
    None
):
    """
    Every raw moment of the ghost is ``(-1)^n`` times the cell's at order ``n``, for
    a cell off equilibrium by 20 % in every population.

    The ghost holds populations, so the Grad rebuild contracts a population toward its
    equilibrium wherever it would be negative, and a cell further off than that has the
    moments of the contraction.
    """
    nx, ny = 48, 24
    solver, fields = walled_start(slab_channel(1), uniform(nx, ny))
    walls = solver.obstacles.walls
    assert walls is not None
    generator = torch.Generator().manual_seed(7)
    for label, populations in fields.dists.items():
        noise = 0.8 + 0.4 * torch.rand(
            populations.shape, generator=generator, dtype=populations.dtype
        )
        fields.dists[label] = populations * noise
    kinetics = solver.kinetics
    frames = solver.frames
    velocity = fields.observables["velocity"]
    temperature = fields.observables["temperature"]
    own = kinetics.frame_of(velocity, temperature)
    entries = {
        population.label: frames.stencil_entries(
            fields.dists[population.label],
            own,
            dim=2,
            grad_contract=population.grad_contract,
        )
        for population in kinetics.populations.populations
    }
    ghost = walls.ghost_moments(fields, entries, frames, radius=2)
    destination, source = mirror_sources(walls.solid, 2)
    assert destination.numel() > 0
    cell_velocity = velocity.flatten(2)[:, :, source]
    cell_temperature = temperature.flatten(2)[:, :, source]
    cell_frame = kinetics.frame_of(cell_velocity, cell_temperature)
    ghost_frame = kinetics.frame_of(-cell_velocity, cell_temperature)
    for population in kinetics.populations.populations:
        label = population.label
        cell = frames.raw_population_moments(
            fields.dists[label].flatten(2)[:, :, source],
            cell_frame,
            grad_contract=population.grad_contract,
        )
        ghost_populations = entries_populations(ghost[label], fields.dists[label])
        carried = frames.raw_population_moments(
            ghost_populations.flatten(2)[:, :, destination],
            ghost_frame,
            grad_contract=population.grad_contract,
        )
        for exponent, value in cell.items():
            expected = (-1.0) ** sum(exponent) * value
            torch.testing.assert_close(carried[exponent], expected)


def test_a_wall_face_has_the_gas_on_one_side_and_a_solid_cell_on_the_other() -> None:
    """In a channel between two slabs the faces whose mass flux is removed are the one
    between the bottom slab and the first row of the gas and the one between the last
    row and the top slab, in every column; along the axis of the slabs, where every row
    is all gas or all solid, there is none."""
    nx, ny = 48, 24
    solver, _ = walled_start(slab_channel(1), uniform(nx, ny))
    walls = solver.obstacles.walls
    assert walls is not None
    across = walls.wall_faces(1, periodic=True)
    assert across.fluid_right.shape == (nx, ny + 1)
    assert across.fluid_right.nonzero()[:, 1].unique().tolist() == [4]
    assert across.fluid_left.nonzero()[:, 1].unique().tolist() == [ny - 4]
    assert int(across.fluid_right.sum()) == int(across.fluid_left.sum()) == nx
    along = walls.wall_faces(0, periodic=True)
    assert not bool(along.fluid_right.any() | along.fluid_left.any())


def test_the_rest_state_of_the_solid_is_not_carried_off_by_a_cell_that_is_not_finite() -> (
    None
):
    """A step leaves no state in a solid cell and may leave a non-finite one: the mean the
    solid is put back to is the gas's alone."""
    nx, ny = 48, 24
    solver, fields = walled_start(slab_channel(1), uniform(nx, ny))
    walls = solver.obstacles.walls
    assert walls is not None
    observables = {
        name: fields.observables[name].clone()
        for name in ("density", "velocity", "temperature")
    }
    observables["density"][..., 0, 0] = torch.nan
    observables["temperature"][..., 1, 1] = torch.inf
    rest = walls.rest(observables)
    for name in ("density", "temperature"):
        assert bool(torch.isfinite(rest[name]).all())
        torch.testing.assert_close(
            rest[name][0, 0][walls.solid],
            torch.ones_like(rest[name][0, 0][walls.solid]),
        )


def test_a_sweep_leaves_the_populations_of_a_solid_cell_as_they_were() -> None:
    """What flows between a solid cell and the ghost cells a face reads past a wall is
    no state to keep (a supersonic stream against an obstacle made the cells deep inside
    it non-finite): the sweep moves the gas and nothing else."""
    nx, ny = 48, 24
    observables = uniform(nx, ny, u=0.4)
    observables["density"][..., nx // 2 :, :] = 0.5
    solver, fields = walled_start(slab_channel(1), observables)
    assert isinstance(solver.transport, SemiLagrangianTransport)
    read = solver.transport.flux_read
    assert read is not None and solver.obstacles.walls is not None
    before = {label: x.clone() for label, x in fields.dists.items()}
    with solver_default_dtype(solver), torch.no_grad():
        read.advect(fields, 1e-3, edges_of(solver, fields))
    solid = solver.obstacles.walls.solid
    for label in solver.kinetics.populations.labels:
        x = fields.dists[label]
        torch.testing.assert_close(
            x[0, :, solid], before[label][0, :, solid], rtol=0.0, atol=0.0
        )
        assert float((x[0, :, ~solid] - before[label][0, :, ~solid]).abs().max()) > 0.0


# -------------------------------------------------------------------- the fluid


def test_the_fluid_mask_of_a_walled_run_is_the_cells_no_wall_holds() -> None:
    run_cfg = walled_run(
        [cylinder()], grid=(64, 32), length=(1.0, 0.5), steps=2, mu=0.002
    )
    solver = finite_volume_solver(build_finite_volume(run_cfg))
    assert solver.obstacles.walls is not None

    mask = solver.fluid_mask()

    assert mask is not None
    assert not bool(solver.obstacles.walls.solid.all())
    torch.testing.assert_close(mask, ~solver.obstacles.walls.solid, rtol=0.0, atol=0.0)


def test_a_run_with_no_obstacle_has_no_fluid_mask() -> None:
    assert finite_volume_solver(solver_for("sod/default")).fluid_mask() is None


# ------------------------------------------------------------------- refusals


def test_a_semi_lagrangian_wall_is_no_slip() -> None:
    wall = "{type: solid_wall, momentum: free_slip}"
    run_cfg = walled_run(
        [cylinder(wall)], grid=(32, 32), length=(1.0, 1.0), steps=2, mu=0.004
    )

    with pytest.raises(ValueError, match="semi-Lagrangian transport is no slip"):
        build_finite_volume(run_cfg)

# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The semi-Lagrangian transport in the fixed gauge, with faces and with walls
(`neurde/solver/finite_volume/transport/ghosts.py` ``FixedDomainEdges.ghost_layers``,
`neurde/solver/finite_volume/boundaries/walls.py` ``GhostWalls.ghost_moments``): the weakly
compressible fluid holds its one population on the lattice's own nodes, so the window
reads populations and not moments in a frame, and a ghost cell is rebuilt from the raw
moments of the cell at the face.

What is pinned: each ghost layer against the cell it is the image of; the boxes they close
against exact symmetries (a slip wall is the mirror of the periodic box twice as long) and
against the states no face may move; a no-slip channel against the viscous rate of its
mode; and the finite-volume step on the same cases.
"""

from __future__ import annotations

import math

import pytest
import torch
from neurde.config.common.boundary_conditions import (
    FixedStateFace,
    OutflowFace,
    ReflectiveFace,
)
from neurde.initialization.context import InitializeContext
from neurde.initialization.loader import stage_boundary
from neurde.kinetic.contracts import GradPopulationContract
from neurde.simulation.rollout_results import forecast_on
from neurde.solver.finite_volume.boundaries.state import BoundaryState
from neurde.solver.finite_volume.populations.frames import node_entries
from neurde.solver.finite_volume.transport.ghosts import DomainEdges
from tests.support.cases import compose_case
from tests.support.finite_volume_solver import finite_volume_solver, invoke_step
from tests.support.solvers import build_finite_volume, solver_default_dtype

CASE = "testing/finite_volume_weakly_compressible_2d"
SEMI_LAGRANGIAN = [
    "~case.solver.transport",
    "++case.solver.transport={type: semi_lagrangian}",
]
FACE_FLUX: list[str] = []
TRANSPORTS = {"semi_lagrangian": SEMI_LAGRANGIAN, "face_flux": FACE_FLUX}

HALF = 32
"""The cells of the walled box along the wall-normal axis: the periodic box it is half
of has twice as many."""
ACROSS = 8
AMPLITUDE = 0.02

REFLECTIVE = "{low: {type: reflective}, high: {type: reflective}}"
OPEN = "{low: {type: outflow}, high: {type: outflow}}"
NO_SLIP = "{type: solid_wall, reconstruction: grad}"


def standing_wave(cells: int) -> torch.Tensor:
    """The density of a cosine, even about both ends of the half box, ``(1, 1, cells,
    ACROSS)``."""
    x = torch.arange(cells, dtype=torch.float64) + 0.5
    rho = 1.0 + AMPLITUDE * torch.cos(math.pi * x / HALF)
    return rho.view(1, 1, cells, 1).expand(1, 1, cells, ACROSS).contiguous()


def run_of(
    transport: list[str],
    faces: str | None,
    cells: int,
    *,
    steps: int = 10,
    obstacles: str | None = None,
):
    """
    The case on *cells* by ``ACROSS`` unit cells: periodic across, closed by *faces*
    along the first axis (periodic when ``None``).

    The viscosity is the one of a box of
    ``HALF`` cells, whatever its length.
    """
    overrides = [
        f"case.discretization.spatial.grid=[{cells},{ACROSS}]",
        f"case.discretization.spatial.length=[{cells}.0,{ACROSS}.0]",
        f"++case.discretization.temporal.grid={steps}",
        "++case.initial_conditions.k=0",
        f"++case.physics.parameters.reynolds={10 * cells // HALF}",
        *transport,
    ]
    if faces is not None:
        overrides += [
            "++case.boundary_conditions.Periodic.axes=[y]",
            "++case.boundary_conditions.x=" + faces,
        ]
    if obstacles is not None:
        overrides.append(f"++case.obstacles=[{obstacles}]")
    return compose_case(CASE, overrides)


def start(run_cfg, density: torch.Tensor, velocity: torch.Tensor):
    """``(solver, fields)`` of *run_cfg* at its start from these primitives."""
    solver = build_finite_volume(run_cfg)
    solver = finite_volume_solver(solver)
    temperature = float(solver.physics.physics_parameters.temperature)
    observables = {
        "density": density,
        "velocity": velocity,
        "temperature": torch.full_like(density, temperature),
    }
    with solver_default_dtype(solver), torch.no_grad():
        fields = solver.initialize_from_primitives(observables)
        stage_boundary(fields, InitializeContext.from_run(run_cfg), solver=solver)
        fields = solver.seed_populations_from_observables(fields)
    return solver, fields


def rollout(run_cfg, density: torch.Tensor, velocity: torch.Tensor, steps: int):
    """The recorded observables after *steps* of *run_cfg* from these primitives."""
    solver, fields = start(run_cfg, density, velocity)
    with solver_default_dtype(solver), torch.no_grad():
        return forecast_on(solver(fields, pred_length=steps, save_results=False))[1]


def at_rest(cells: int) -> tuple[torch.Tensor, torch.Tensor]:
    return (
        torch.ones(1, 1, cells, ACROSS, dtype=torch.float64),
        torch.zeros(1, 2, cells, ACROSS, dtype=torch.float64),
    )


# ------------------------------------------------------------------- the ghost layers


def mirrored_nodes(solver) -> list[int]:
    """For each node of the lattice, the node with the opposite normal velocity."""
    nodes = solver.kinetics.lattice_for(GradPopulationContract.F).velocities
    flipped = nodes * torch.tensor([-1.0, 1.0], dtype=nodes.dtype)
    return [
        int((nodes - flipped[k]).pow(2).sum(dim=1).argmin()) for k in range(len(nodes))
    ]


@pytest.fixture(scope="module")
def stepped_box():
    """A standing wave on the half box after a few steps, so the populations hold non-
    equilibrium parts."""
    run_cfg = run_of(SEMI_LAGRANGIAN, REFLECTIVE, HALF)
    velocity = torch.zeros(1, 2, HALF, ACROSS, dtype=torch.float64)
    x = torch.arange(HALF, dtype=torch.float64) + 0.5
    velocity[:, 0] = 0.03 * torch.sin(math.pi * x / HALF).view(HALF, 1)
    solver, fields = start(run_cfg, standing_wave(HALF), velocity)
    with torch.no_grad(), solver_default_dtype(build_finite_volume(run_cfg)):
        for _ in range(5):
            fields, accepted = invoke_step(solver, fields)
            assert accepted
    return solver, fields


def edges_of(solver, low, high, radius: int = 3) -> DomainEdges:
    return DomainEdges.build(
        kinetics=solver.kinetics,
        frames=solver.frames,
        grid=solver.context.grid,
        boundary=BoundaryState({"x": (low, high)}),
        radius=radius,
        time=torch.zeros(1, dtype=torch.float64),
        dt=0.0,
    )


def extended(solver, fields, low, high, radius: int = 3):
    population = fields.dists["ft"]
    return edges_of(solver, low, high, radius).extend(
        {"ft": node_entries(population, 2)},
        radius=radius,
        axes=[0],
        populations={"ft": population},
    )["ft"]


def test_a_reflective_face_holds_the_mirror_image_of_the_cells_at_it(
    stepped_box,
) -> None:
    """Layer ``j`` past a wall is the cell ``j - 1`` in with each population on the node
    of the opposite normal velocity: what the moments of the Grad map rebuild, since the
    nodes of this lattice carry no more than the moments do."""
    solver, fields = stepped_box
    population = fields.dists["ft"]
    mirror = mirrored_nodes(solver)
    reflective = ReflectiveFace(type="reflective")

    ghosts = extended(solver, fields, reflective, reflective)

    assert float((population - population.mean(dim=1, keepdim=True)).abs().max()) > 1e-3
    for node in range(population.shape[1]):
        entry = ghosts[(node,)]
        assert entry.shape[1] == HALF + 6
        assert torch.equal(entry[:, 3:-3], population[:, node])
        for layer in range(3):
            torch.testing.assert_close(
                entry[:, 2 - layer],
                population[:, mirror[node], layer],
                rtol=0.0,
                atol=1e-14,
            )
            torch.testing.assert_close(
                entry[:, HALF + 3 + layer],
                population[:, mirror[node], HALF - 1 - layer],
                rtol=0.0,
                atol=1e-14,
            )


def test_an_open_face_repeats_the_cell_at_it_in_the_fixed_gauge(stepped_box) -> None:
    solver, fields = stepped_box
    population = fields.dists["ft"]
    open_face = OutflowFace(type="outflow")

    ghosts = extended(solver, fields, open_face, open_face)

    for node in range(population.shape[1]):
        entry = ghosts[(node,)]
        for layer in range(3):
            torch.testing.assert_close(
                entry[:, layer], population[:, node, 0], rtol=0.0, atol=1e-14
            )
            torch.testing.assert_close(
                entry[:, -1 - layer], population[:, node, -1], rtol=0.0, atol=1e-14
            )


def test_open_and_reflective_ghosts_keep_what_the_contract_does_not(
    stepped_box,
) -> None:
    """A cell holds more than its Grad contract preserves (a D2Q9 population has nine
    numbers, the contract of order two six): an open face repeats all of it and a
    reflective one mirrors all of it, so a shear that crosses an open face is not
    stressed by it."""
    solver, fields = stepped_box
    generator = torch.Generator().manual_seed(1)
    population = torch.randn(
        fields.dists["ft"].shape, generator=generator, dtype=torch.float64
    )
    mirror = mirrored_nodes(solver)
    fields = fields.clone()
    fields.dists["ft"] = population
    open_face = OutflowFace(type="outflow")
    reflective = ReflectiveFace(type="reflective")

    opened = extended(solver, fields, open_face, open_face)
    reflected = extended(solver, fields, reflective, reflective)

    for node in range(population.shape[1]):
        for layer in range(3):
            torch.testing.assert_close(
                opened[(node,)][:, layer], population[:, node, 0], rtol=0.0, atol=0.0
            )
            torch.testing.assert_close(
                opened[(node,)][:, -1 - layer],
                population[:, node, -1],
                rtol=0.0,
                atol=0.0,
            )
            torch.testing.assert_close(
                reflected[(node,)][:, 2 - layer],
                population[:, mirror[node], layer],
                rtol=0.0,
                atol=0.0,
            )
            torch.testing.assert_close(
                reflected[(node,)][:, HALF + 3 + layer],
                population[:, mirror[node], HALF - 1 - layer],
                rtol=0.0,
                atol=0.0,
            )


def test_a_fixed_state_face_holds_the_equilibrium_of_the_state(stepped_box) -> None:
    """The layers past a ``fixed_state`` face are the populations of the gas of that
    state, whatever the cells next to it hold."""
    solver, fields = stepped_box
    density, speed = 0.9, 0.04
    parameters = solver.physics.physics_parameters
    pressure = density * float(parameters.R_specific * parameters.temperature)
    face = FixedStateFace(type="fixed_state", state=(density, speed, pressure))

    ghosts = extended(solver, fields, face, face)

    temperature = solver.physics.physics_parameters.temperature.reshape(1, 1, 1, 1)
    shape = (1, 1, 1, ACROSS)
    equilibrium = solver.kinetics.equilibrium_populations(
        {
            "density": torch.full(shape, density, dtype=torch.float64),
            "velocity": torch.cat(
                (
                    torch.full(shape, speed, dtype=torch.float64),
                    torch.zeros(shape, dtype=torch.float64),
                ),
                dim=1,
            ),
            "temperature": temperature.expand(shape).to(torch.float64),
        }
    )["ft"]
    for node in range(equilibrium.shape[1]):
        for layer in range(3):
            torch.testing.assert_close(
                ghosts[(node,)][:, layer],
                equilibrium[:, node, 0],
                rtol=0.0,
                atol=1e-12,
            )


def test_the_cell_beyond_a_face_is_the_mirror_image_of_the_cell_at_it_and_beyond_an_open_one_the_cell(
    stepped_box,
) -> None:
    """What the realizability limiter reads past a face of the fixed gauge
    (:meth:`~neurde.solver.finite_volume.transport.ghosts.DomainEdges.beyond`): one cell, as a
    ghost layer is."""
    solver, fields = stepped_box
    population = fields.dists["ft"]
    mirror = mirrored_nodes(solver)
    reflective, open_face = (
        ReflectiveFace(type="reflective"),
        OutflowFace(type="outflow"),
    )

    walled = edges_of(solver, reflective, reflective).beyond(
        {"ft": population}, fields.observables, 0
    )
    opened = edges_of(solver, open_face, open_face).beyond(
        {"ft": population}, fields.observables, 0
    )

    for node in range(population.shape[1]):
        for ghost, index in zip(walled, (0, -1), strict=True):
            torch.testing.assert_close(
                ghost.populations["ft"][:, mirror[node], 0],
                population[:, node, index],
                rtol=0.0,
                atol=1e-14,
            )
        for ghost, index in zip(opened, (0, -1), strict=True):
            torch.testing.assert_close(
                ghost.populations["ft"][:, node, 0],
                population[:, node, index],
                rtol=0.0,
                atol=1e-14,
            )


# ------------------------------------------------------------------------ the boxes


@pytest.mark.parametrize("transport", TRANSPORTS)
def test_a_slip_walled_box_is_the_half_of_the_periodic_box_twice_as_long(
    transport: str,
) -> None:
    """A standing wave between two walls and the same wave on a periodic box twice as
    long are one flow: the box is mirror symmetric and so are the ghost layers, so the
    states agree cell by cell, and the walls keep every bit of the mass. A node at rest
    along the normal (D2Q9 has one) takes the mean of the two sides of a face of the
    finite-volume step, as it must for the step to commute with the mirror image."""
    steps = 60
    walled = rollout(
        run_of(TRANSPORTS[transport], REFLECTIVE, HALF, steps=steps),
        standing_wave(HALF),
        at_rest(HALF)[1],
        steps,
    )
    periodic = rollout(
        run_of(TRANSPORTS[transport], None, 2 * HALF, steps=steps),
        standing_wave(2 * HALF),
        at_rest(2 * HALF)[1],
        steps,
    )

    torch.testing.assert_close(
        walled["density"][0, 0],
        periodic["density"][0, 0, :HALF],
        rtol=0.0,
        atol=1e-11,
    )
    # The wave moved: the comparison is not between two uniform boxes.
    assert float((walled["density"][0, 0] - standing_wave(HALF)[0, 0]).abs().max()) > (
        0.1 * AMPLITUDE
    )
    assert float(walled["velocity"].abs().max()) > 1e-3
    assert float(walled["density"][0, 0].sum()) == pytest.approx(
        HALF * ACROSS, abs=1e-11
    )


@pytest.mark.parametrize("transport", TRANSPORTS)
@pytest.mark.parametrize(
    ("faces", "speed"),
    [(REFLECTIVE, 0.0), (OPEN, 0.05)],
    ids=("walls-at-rest", "open-stream"),
)
def test_a_uniform_gas_is_not_moved_by_the_faces(
    transport: str, faces: str, speed: float
) -> None:
    density, velocity = at_rest(HALF)
    velocity[:, 0] = speed

    after = rollout(run_of(TRANSPORTS[transport], faces, HALF), density, velocity, 20)

    torch.testing.assert_close(after["density"], density, rtol=0.0, atol=1e-12)
    torch.testing.assert_close(after["velocity"], velocity, rtol=0.0, atol=1e-12)


# ------------------------------------------------------------------------ the walls

WALL_ROWS = 2
CHANNEL = 24
"""The cells across the channel, walls included."""


def channel_rate(
    transport: list[str], steps: tuple[int, int]
) -> tuple[float, float, float]:
    """``(rate, H, fluid mass error)`` of ``sin(pi y / H)`` between two no-slip walls,
    measured between two runs of *steps* from the same start."""
    bottom = (
        f"{{kind: Box, enforcement: link_wall, control_id: bottom, low: [0, 0], "
        f"high: [{ACROSS - 1}, {WALL_ROWS - 1}], wall: {NO_SLIP}}}"
    )
    top = (
        f"{{kind: Box, enforcement: link_wall, control_id: top, "
        f"low: [0, {CHANNEL - WALL_ROWS}], high: [{ACROSS - 1}, {CHANNEL - 1}], "
        f"wall: {NO_SLIP}}}"
    )
    height = CHANNEL - 2 * WALL_ROWS
    rows = torch.arange(CHANNEL, dtype=torch.float64)
    fluid = (rows >= WALL_ROWS) & (rows < CHANNEL - WALL_ROWS)
    shape = torch.where(
        fluid,
        torch.sin(math.pi * (rows - WALL_ROWS + 0.5) / height),
        torch.zeros_like(rows),
    )
    amplitudes: list[tuple[float, float]] = []
    mass = 0.0
    viscosity = 0.0
    for count in steps:
        run_cfg = compose_case(
            CASE,
            [
                f"++case.obstacles=[{bottom}, {top}]",
                f"case.discretization.spatial.grid=[{ACROSS},{CHANNEL}]",
                f"case.discretization.spatial.length=[{ACROSS}.0,{CHANNEL}.0]",
                f"++case.discretization.temporal.grid={count}",
                "++case.initial_conditions.k=0",
                *transport,
            ],
        )
        density = torch.ones(1, 1, ACROSS, CHANNEL, dtype=torch.float64)
        velocity = torch.zeros(1, 2, ACROSS, CHANNEL, dtype=torch.float64)
        velocity[:, 0] = 0.02 * shape.view(1, CHANNEL).expand(ACROSS, CHANNEL)
        solver, fields = start(run_cfg, density, velocity)
        with solver_default_dtype(solver), torch.no_grad():
            recorded = forecast_on(
                solver(fields, pred_length=count, save_results=False)
            )[1]
        profile = recorded["velocity"][0, 0].mean(dim=0)
        amplitudes.append(
            (float(recorded["time"]), float((profile * shape).sum() / (shape**2).sum()))
        )
        mass = float(recorded["density"][0, 0][:, fluid].sum()) - ACROSS * height
        viscosity = float(solver.physics.kinematic_viscosity_lattice)
    (t1, a1), (t2, a2) = amplitudes
    return (
        -math.log(a2 / a1) / (t2 - t1) / (viscosity * (math.pi / height) ** 2),
        height,
        mass,
    )


@pytest.mark.parametrize(
    "transport",
    [
        pytest.param(name, marks=pytest.mark.slow) if name == "face_flux" else name
        for name in TRANSPORTS
    ],
)
def test_a_no_slip_channel_decays_its_mode_at_the_viscosity_and_keeps_its_mass(
    transport: str,
) -> None:
    """
    ``u_x = U sin(pi y / H)`` between two no-slip walls decays at ``nu (pi / H)^2``:

    the wall is at the face (``H`` is the fluid rows) and a flat wall's reflection is
    exact, so no mass crosses it.
    """
    ratio, _, mass = channel_rate(TRANSPORTS[transport], steps=(60, 240))

    assert ratio == pytest.approx(1.0, abs=0.05)
    assert mass == pytest.approx(0.0, abs=1e-9)

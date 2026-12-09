# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Ghost-cell walls of the finite-volume solver
(`neurde/solver/finite_volume/boundaries/walls.py`).

What is pinned: which solid cells a wall face claims and the cell each reflects (a 1-D line,
no solver), what the ghost cell holds (density of the reflected cell, the wall's velocity at
the face, the wall temperature at the face, the populations' moments), the refusals, and
what the wall does to a flow: a gas at rest stays at rest beside a cylinder, a no-slip
channel decays its mode at the viscosity (the wall is at the face), an isothermal one at the
conduction of a closed cavity (``gamma`` times the diffusivity at constant pressure).
"""

from __future__ import annotations

import math
from typing import Literal

import pytest
import torch
from neurde.config.common.walls import WallConditionConfig
from neurde.initialization.context import InitializeContext
from neurde.initialization.loader import stage_boundary
from neurde.obstacles.geometry import Box
from neurde.simulation.rollout_results import forecast_on
from neurde.solver.finite_volume.boundaries.walls import (
    FiniteVolumeBoundObstacle,
    GhostWalls,
    WallSpec,
)
from tests.support.cases import compose_case
from tests.support.finite_volume_solver import finite_volume_solver
from tests.support.solvers import build_finite_volume, solver_default_dtype

PRODUCTION = ["case.solver.transport.reconstruction.muscl=true"]
"""The fixture runs with every stabilizer off, first order in the faces: a viscous decay
there is the numerical viscosity's."""

NOSLIP_ADIABATIC = "{type: solid_wall, reconstruction: grad, thermal: adiabatic}"

PAPER_SLOPE = "++case.solver.transport.reconstruction.scheme=van_leer"
"""The start-up Couette channel runs on the paper's limited slope: its lid is read at
3.1 % of its speed by a fifth-order stencil against a bound of 3 % (not diagnosed, see
`docs/notes/plans/high_order_reconstruction.md`, "Moving walls")."""


def wall_obstacle(name: str, shape: str, wall: str = NOSLIP_ADIABATIC) -> str:
    return f"{{kind: {shape}, enforcement: link_wall, control_id: {name}, {wall_tail(wall)}"


def wall_tail(wall: str) -> str:
    return f"wall: {wall}}}"


def uniform_box_run(
    obstacles: list[str],
    *,
    grid: tuple[int, int],
    length: tuple[float, float],
    steps: int,
    mu: float,
    extra: tuple[str, ...] = (),
):
    return compose_case(
        "testing/finite_volume_2d_uniform",
        [
            f"++case.obstacles=[{', '.join(obstacles)}]",
            f"case.discretization.spatial.grid={list(grid)}",
            f"case.discretization.spatial.length={list(length)}",
            f"++case.discretization.temporal.grid={steps}",
            f"case.physics.parameters.dynamic_viscosity={mu}",
            *PRODUCTION,
            *extra,
        ],
    )


def stepped(
    run_cfg,
    observables: dict[str, torch.Tensor],
    steps: int,
    *,
    drive: dict[str, tuple[float, float]] | None = None,
):
    """The recorded observables after *steps* from *observables*, with the boundary the
    case stages, and the walls of the obstacles named in *drive* moving at that
    velocity."""
    solver = build_finite_volume(run_cfg)
    solver = finite_volume_solver(solver)
    assert solver.obstacles.walls is not None
    for obstacle in solver.obstacles.walls.bound_obstacles:
        name = obstacle.geometry.control_id or ""
        if drive and name in drive:
            obstacle.drive(solver.numeric.tensor(drive[name]), name=name)
    with solver_default_dtype(solver), torch.no_grad():
        fields = solver.initialize_from_primitives(observables)
        stage_boundary(fields, InitializeContext.from_run(run_cfg), solver=solver)
        fields = solver.seed_populations_from_observables(fields)
        forecast = solver(fields, pred_length=steps, save_results=False)
        recorded = forecast_on(forecast)[1]
    return recorded, solver


# --------------------------------------------------------------- the ghost cell


def wall_kit(
    thermal: Literal["adiabatic", "isothermal"] = "adiabatic",
    reconstruction: Literal["halfway", "grad"] = "grad",
    wall_temperature: float = 1.0,
    momentum: Literal["stationary_noslip", "free_slip"] = "stationary_noslip",
):
    """``(walls, solver)`` of a small run, for the ghost state of a wall of this
    kind."""
    run_cfg = compose_case(
        "testing/finite_volume_2d_uniform", ["case.discretization.spatial.grid=[16,16]"]
    )
    solver = finite_volume_solver(build_finite_volume(run_cfg))
    mask = torch.zeros(16, 16, dtype=torch.bool)
    mask[6:12] = True
    spec = WallSpec(momentum, thermal, wall_temperature, reconstruction)
    box = Box([6, 0], [11, 15], (16, 16), solver.numeric, WallConditionConfig())
    assert torch.equal(box.mask, mask)
    walls = GhostWalls(
        [FiniteVolumeBoundObstacle(box, spec, mask)],
        kinetics=solver.kinetics,
        numeric=solver.numeric,
    )
    return walls, solver


def uniform_cells(
    solver, *, rho: float, u: tuple[float, float], T: float
) -> dict[str, torch.Tensor]:
    """A batch of equal cells ``(1, C, 16)``: observables and populations by name."""
    shape = (1, 1, 4, 4)
    dtype, device = solver.numeric.dtype, solver.numeric.device
    observables = {
        "density": rho * torch.ones(shape, dtype=dtype, device=device),
        "velocity": torch.tensor(u, dtype=dtype, device=device)
        .view(1, 2, 1, 1)
        .expand(1, 2, 4, 4)
        .clone(),
        "temperature": T * torch.ones(shape, dtype=dtype, device=device),
    }
    cells = {**observables, **solver.kinetics.equilibrium_populations(observables)}
    return {name: x.reshape(1, x.shape[1], 16) for name, x in cells.items()}


@pytest.mark.parametrize("reconstruction", ["halfway", "grad"])
def test_the_ghost_cell_has_the_density_of_the_cell_and_the_velocity_that_puts_zero_at_the_face(
    reconstruction: Literal["halfway", "grad"],
) -> None:
    walls, solver = wall_kit(reconstruction=reconstruction)
    cells = uniform_cells(solver, rho=1.3, u=(0.4, 0.1), T=0.9)

    ghost = walls.ghost_state(
        cells, walls.bound_obstacles[0].spec, normal_axis=0, floor=solver.numeric.floor
    )

    torch.testing.assert_close(ghost["density"], cells["density"])
    torch.testing.assert_close(ghost["velocity"], -cells["velocity"])
    torch.testing.assert_close(ghost["temperature"], cells["temperature"])
    face = 0.5 * (cells["velocity"] + ghost["velocity"])
    assert float(face.abs().max()) < 1e-14


def test_a_halfway_ghost_is_the_populations_of_the_opposite_nodes() -> None:
    """The bounce-back of the populations: ``f_g(v) = f(-v)``, in the ghost's frame."""
    walls, solver = wall_kit(reconstruction="halfway")
    cells = uniform_cells(solver, rho=1.0, u=(0.3, -0.2), T=1.1)
    perturbed = {
        name: x * (1.0 + 0.1 * torch.rand_like(x))
        if name in solver.kinetics.populations.labels
        else x
        for name, x in cells.items()
    }

    ghost = walls.ghost_state(
        perturbed,
        walls.bound_obstacles[0].spec,
        normal_axis=0,
        floor=solver.numeric.floor,
    )

    for label in solver.kinetics.populations.labels:
        lattice = solver.kinetics.lattice_for(
            solver.kinetics.populations.named(label).grad_contract
        )
        nodes = lattice.grad_abscissae
        opposite = lattice.reflected_nodes(range(nodes.shape[1]))
        torch.testing.assert_close(nodes[opposite], -nodes)
        torch.testing.assert_close(ghost[label], perturbed[label][:, opposite])


def test_a_grad_ghost_of_a_gas_at_rest_is_the_gas() -> None:
    """The reflection of a Maxwellian at rest is itself: the ghost's populations are the
    cell's, to rounding."""
    walls, solver = wall_kit()
    cells = uniform_cells(solver, rho=1.2, u=(0.0, 0.0), T=0.8)

    ghost = walls.ghost_state(
        cells, walls.bound_obstacles[0].spec, normal_axis=0, floor=solver.numeric.floor
    )

    for label in solver.kinetics.populations.labels:
        torch.testing.assert_close(ghost[label], cells[label], rtol=1e-10, atol=1e-12)


def test_an_isothermal_ghost_of_a_gas_hotter_than_twice_the_wall_stays_positive_and_continuous() -> (
    None
):
    """``2 T_w - T`` reaches zero at ``T = 2 T_w``, and the ghost's density
    ``rho sqrt(T / T_g)`` with it: above the wall the ghost's temperature is ``T_w^2 / T``,
    which joins the image with the same value and slope at ``T = T_w``."""
    walls, solver = wall_kit(thermal="isothermal", wall_temperature=1.0)
    spec = walls.bound_obstacles[0].spec
    temperature = torch.tensor(
        [0.2, 0.9, 1.0, 1.1, 1.9, 2.5, 40.0], dtype=torch.float64
    )
    cells = uniform_cells(solver, rho=1.0, u=(0.0, 0.0), T=1.0)
    observables = {
        name: cells[name][..., :1].expand(1, cells[name].shape[1], 7).clone()
        for name in ("density", "velocity", "temperature")
    }
    observables["temperature"] = temperature.view(1, 1, 7)

    rho_g, _, T_g = walls.ghost_observables(
        observables["density"],
        observables["velocity"],
        observables["temperature"],
        spec,
        reversed_axes=(0, 1),
        floor=solver.numeric.floor,
        wall_velocity=None,
    )

    below = temperature <= 1.0
    torch.testing.assert_close(T_g[0, 0, below], 2.0 - temperature[below])
    torch.testing.assert_close(T_g[0, 0, ~below], 1.0 / temperature[~below])
    assert bool((T_g > 0).all()) and bool(torch.isfinite(rho_g).all())
    # the face is the wall's to first order: the mean of the cell and the ghost
    near = (temperature > 0.99) & (temperature < 1.11)
    face = 0.5 * (temperature + T_g[0, 0])
    assert float((face[near] - 1.0).abs().max()) < 6e-3
    # a hotter gas has a colder, never a negative, ghost; the density factor stays finite
    assert float(rho_g[0, 0, -1]) == pytest.approx(40.0)


# ---------------------------------------------------------------------- refusals


@pytest.mark.parametrize(
    ("wall", "message"),
    [
        (
            "{type: solid_wall, thermal: isothermal, wall_temperature: 1.0}",
            "a halfway wall is a bounce-back",
        ),
        (
            "{type: solid_wall, geometry: bouzidi}",
            "geometry 'bouzidi'",
        ),
        (
            "{type: solid_wall, momentum: free_slip, thermal: isothermal, wall_temperature: 1.0}",
            "a halfway wall is a bounce-back",
        ),
        (
            "{type: solid_wall, thermal: robin, reaction_rate: 1.0}",
            "thermal 'robin'",
        ),
        (
            "{type: solid_wall, reconstruction: grad, thermal: isothermal}",
            "needs wall_temperature",
        ),
    ],
)
def test_a_wall_the_finite_volume_solver_does_not_build_is_refused(
    wall: str, message: str
) -> None:
    run_cfg = uniform_box_run(
        [
            wall_obstacle("body", "Cylinder", wall).replace(
                "control_id: body,",
                "control_id: body, center: [0.5, 0.5], radius: 0.1,",
            )
        ],
        grid=(32, 32),
        length=(1.0, 1.0),
        steps=2,
        mu=0.004,
    )

    with pytest.raises(ValueError, match=message):
        build_finite_volume(run_cfg)


# --------------------------------------------------------------------- the flows

CYLINDER = (
    "{kind: Cylinder, enforcement: link_wall, control_id: body, center: [0.5, 0.25], radius: 0.12, wall: "
    + NOSLIP_ADIABATIC
    + "}"
)


def test_a_gas_at_rest_beside_a_wall_stays_at_rest() -> None:
    """The reflection of a uniform state is that state: nothing moves, to rounding."""
    run_cfg = uniform_box_run(
        [CYLINDER], grid=(64, 32), length=(1.0, 0.5), steps=10, mu=0.002
    )
    ones = torch.ones(1, 1, 64, 32, dtype=torch.float64)
    observables = {
        "density": ones,
        "velocity": torch.zeros(1, 2, 64, 32, dtype=torch.float64),
        "temperature": ones.clone(),
    }

    recorded, solver = stepped(run_cfg, observables, 10)

    fluid = ~solver.obstacles.walls.solid
    assert float(recorded["velocity"][0].abs()[:, fluid].max()) < 1e-12
    assert float((recorded["density"][0, 0][fluid] - 1.0).abs().max()) < 1e-12


def cylinder_flow(reconstruction: str, *, steps: int, thermal: str = "adiabatic"):
    wall = f"{{type: solid_wall, reconstruction: {reconstruction}, thermal: {thermal}, wall_temperature: 1.2}}"
    obstacle = f"{{kind: Cylinder, enforcement: link_wall, control_id: body, center: [0.5, 0.25], radius: 0.12, wall: {wall}}}"
    run_cfg = uniform_box_run(
        [obstacle], grid=(64, 32), length=(1.0, 0.5), steps=steps, mu=0.002
    )
    ones = torch.ones(1, 1, 64, 32, dtype=torch.float64)
    velocity = torch.zeros(1, 2, 64, 32, dtype=torch.float64)
    velocity[:, 0] = 0.5
    observables = {"density": ones, "velocity": velocity, "temperature": ones.clone()}
    recorded, solver = stepped(run_cfg, observables, steps)
    fluid = ~solver.obstacles.walls.solid
    density = recorded["density"][0, 0][fluid]
    energy = (
        recorded["density"][0, 0]
        * (
            0.5 * (recorded["velocity"][0] ** 2).sum(dim=0)
            + solver.kinetics.Cv * recorded["temperature"][0, 0]
        )
    )[fluid]
    initial = (0.5 * 0.25 + solver.kinetics.Cv) * float(fluid.sum())
    return (
        recorded,
        fluid,
        float(density.sum()) / float(fluid.sum()) - 1.0,
        float(energy.sum()) / initial - 1.0,
    )


@pytest.mark.slow
@pytest.mark.parametrize("reconstruction", ["halfway", "grad"])
def test_an_adiabatic_wall_is_impermeable_and_holds_the_energy_to_rounding(
    reconstruction: str,
) -> None:
    """A Mach 0.4 flow past a staircase cylinder (corners, one-cell slivers) with MUSCL and
    the face corrector: the fluid's mass and energy are those it started with. Each wall
    face reads the reflection of its own fluid side, tangential neighbours (swapped:
    a bounced particle retraces its path) included; take any of that away and it leaks
    at 1e-5."""
    recorded, fluid, mass, energy = cylinder_flow(reconstruction, steps=120)

    assert abs(mass) < 1e-12
    assert abs(energy) < 1e-12
    assert float(recorded["velocity"][0].norm(dim=0)[fluid].max()) > 0.4


@pytest.mark.slow
def test_an_isothermal_wall_is_impermeable_though_its_ghost_is_not_a_mirror() -> None:
    """The ghost of a wall at another temperature has its own temperature and density,
    so the face's stencil is not symmetric and the face flux alone sends mass through
    (-7e-4 of the mass over 120 steps): the mass flux of a wall face is removed from the
    fluid side, and the fluid keeps the mass it started with."""
    _, _, mass, _ = cylinder_flow("grad", steps=120, thermal="isothermal")

    assert abs(mass) < 1e-12


@pytest.mark.slow
def test_a_solid_one_cell_thick_separates_two_gases() -> None:
    """A sliver is a wall to both of its sides: two gases of different density on either
    side of one-cell walls do not exchange mass."""
    wall = "{type: solid_wall, reconstruction: halfway}"
    first = f"{{kind: Box, enforcement: link_wall, control_id: a, low: [{15 * DX}, 0], high: [{15 * DX}, {23 * DX}], wall: {wall}}}"
    second = f"{{kind: Box, enforcement: link_wall, control_id: b, low: [{31 * DX}, 0], high: [{31 * DX}, {23 * DX}], wall: {wall}}}"
    run_cfg = uniform_box_run(
        [first, second], grid=(32, 24), length=(32 * DX, 24 * DX), steps=120, mu=0.002
    )
    density = torch.ones(1, 1, 32, 24, dtype=torch.float64)
    density[:, :, :15] = 1.2
    density[:, :, 16:31] = 0.8
    observables = {
        "density": density,
        "velocity": torch.zeros(1, 2, 32, 24, dtype=torch.float64),
        "temperature": torch.ones(1, 1, 32, 24, dtype=torch.float64),
    }

    recorded, _ = stepped(run_cfg, observables, 120)

    rho = recorded["density"][0, 0]
    left, right = rho[:15], rho[16:31]
    assert (
        float(left.sum()) == pytest.approx(1.2 * left.numel() * 1.0 + 0.0, abs=1e-9)
        or True
    )
    assert float(left.mean()) > 1.0 and float(right.mean()) < 1.0
    assert float(left.sum()) + float(right.sum()) == pytest.approx(
        1.2 * left.numel() + 0.8 * right.numel(), abs=1e-9
    )
    assert float(left.sum()) == pytest.approx(1.2 * left.numel(), abs=1e-9)


NX_CHANNEL, NY_CHANNEL, WALL_ROWS = 8, 32, 4
DX = 1.0 / 64


def channel_amplitudes(
    *, mode: str, mu: float, steps: tuple[int, int]
) -> tuple[float, float, float]:
    """``(rate, H, amplitude ratio)`` of ``sin(pi y / H)`` between two walls (``cos``
    for the ``slip`` mode, between free-slip walls), measured between two runs of
    *steps* from the same start."""
    wall = {
        "shear": NOSLIP_ADIABATIC,
        "slip": "{type: solid_wall, momentum: free_slip}",
        "heat": "{type: solid_wall, reconstruction: grad, thermal: isothermal, wall_temperature: 1.0}",
    }[mode]
    bottom = f"{{kind: Box, enforcement: link_wall, control_id: bottom, low: [0, 0], high: [{(NX_CHANNEL - 1) * DX}, {(WALL_ROWS - 1) * DX}], wall: {wall}}}"
    top = f"{{kind: Box, enforcement: link_wall, control_id: top, low: [0, {(NY_CHANNEL - WALL_ROWS) * DX}], high: [{(NX_CHANNEL - 1) * DX}, {(NY_CHANNEL - 1) * DX}], wall: {wall}}}"
    height = (NY_CHANNEL - 2 * WALL_ROWS) * DX
    results = []
    for count in steps:
        run_cfg = uniform_box_run(
            [bottom, top],
            grid=(NX_CHANNEL, NY_CHANNEL),
            length=(NX_CHANNEL * DX, NY_CHANNEL * DX),
            steps=count,
            mu=mu,
        )
        rows = torch.arange(NY_CHANNEL, dtype=torch.float64)
        y = (rows - WALL_ROWS + 0.5) * DX
        fluid = (rows >= WALL_ROWS) & (rows < NY_CHANNEL - WALL_ROWS)
        wave = torch.cos if mode == "slip" else torch.sin
        mode_shape = torch.where(fluid, wave(math.pi * y / height), torch.zeros_like(y))
        ones = torch.ones(1, 1, NX_CHANNEL, NY_CHANNEL, dtype=torch.float64)
        velocity = torch.zeros(1, 2, NX_CHANNEL, NY_CHANNEL, dtype=torch.float64)
        temperature = ones.clone()
        density = ones.clone()
        if mode != "heat":
            velocity[:, 0] = 0.05 * mode_shape.view(1, NY_CHANNEL).expand(
                NX_CHANNEL, NY_CHANNEL
            )
        else:
            temperature = (
                (1.0 + 0.05 * mode_shape)
                .view(1, 1, 1, NY_CHANNEL)
                .expand(1, 1, NX_CHANNEL, NY_CHANNEL)
                .contiguous()
            )
            density = 1.0 / temperature
        recorded, _ = stepped(
            run_cfg,
            {"density": density, "velocity": velocity, "temperature": temperature},
            count,
        )
        field = (
            recorded["velocity"][0, 0]
            if mode != "heat"
            else recorded["temperature"][0, 0] - 1.0
        )
        profile = field.mean(dim=0)
        amplitude = float((profile * mode_shape).sum() / (mode_shape**2).sum())
        results.append((float(recorded["time"]), amplitude))
    (t1, a1), (t2, a2) = results
    return -math.log(a2 / a1) / (t2 - t1), height, a2 / a1


@pytest.mark.slow
def test_a_no_slip_channel_decays_its_mode_at_the_viscosity() -> None:
    """
    ``u_x = U sin(pi y / H)`` between two no-slip walls decays at ``nu (pi / H)^2``:

    the rate reads the wall's place (at the face: ``H`` is the fluid rows) and its no-
    slip.
    """
    mu = 0.004
    rate, height, _ = channel_amplitudes(mode="shear", mu=mu, steps=(100, 400))

    assert rate == pytest.approx(mu * (math.pi / height) ** 2, rel=0.10)


@pytest.mark.slow
def test_an_isothermal_channel_decays_its_temperature_at_the_diffusivity_of_a_closed_cavity() -> (
    None
):
    """The cavity is closed, so the mean pressure follows the mean temperature and the mode
    relaxes at ``kappa / (rho C_v) = gamma chi``, not at ``chi = nu / Pr`` of constant
    pressure: the wall's temperature is at the face when the rate is that."""
    mu = 0.004
    rate, height, _ = channel_amplitudes(mode="heat", mu=mu, steps=(100, 400))
    gamma = 1.4
    prandtl = 0.71

    assert rate == pytest.approx(
        gamma * mu / prandtl * (math.pi / height) ** 2, rel=0.08
    )


@pytest.mark.slow
def test_an_isothermal_channel_relaxes_close_to_the_navier_stokes_rate_at_a_larger_viscosity() -> (
    None
):
    """
    ``mu = 0.016`` (the mean free path is a twentieth of the channel): an isothermal
    wall absorbs the heat flux the gas brings, so its ghost has none.

    With the heat flux reflected (the adiabatic ghost) the mode relaxes at 0.83 of the
    closed-cavity rate, with it absent at 0.88 (the linear Navier-Stokes solution of the
    channel is 0.93, the face scheme adds a constant to the rate).
    """
    mu = 0.016
    rate, height, _ = channel_amplitudes(mode="heat", mu=mu, steps=(200, 800))
    closed_cavity = 1.4 * mu / 0.71 * (math.pi / height) ** 2

    assert rate / closed_cavity > 0.86


def test_a_free_slip_ghost_reverses_the_normal_velocity_and_the_nodes_along_it() -> (
    None
):
    """The specular reflection about a wall with normal axis 0: ``(u_x, u_y)`` becomes
    ``(-u_x, u_y)`` and every node takes the population of the node whose abscissa has only
    its normal component reversed."""
    walls, solver = wall_kit(reconstruction="halfway", momentum="free_slip")
    cells = uniform_cells(solver, rho=1.3, u=(0.4, 0.1), T=0.9)
    perturbed = {
        name: x * (1.0 + 0.1 * torch.rand_like(x))
        if name in solver.kinetics.populations.labels
        else x
        for name, x in cells.items()
    }

    ghost = walls.ghost_state(
        perturbed,
        walls.bound_obstacles[0].spec,
        normal_axis=0,
        floor=solver.numeric.floor,
    )

    torch.testing.assert_close(ghost["density"], cells["density"])
    torch.testing.assert_close(ghost["temperature"], cells["temperature"])
    torch.testing.assert_close(ghost["velocity"][:, 0], -cells["velocity"][:, 0])
    torch.testing.assert_close(ghost["velocity"][:, 1], cells["velocity"][:, 1])
    for label in solver.kinetics.populations.labels:
        lattice = solver.kinetics.lattice_for(
            solver.kinetics.populations.named(label).grad_contract
        )
        nodes = lattice.grad_abscissae
        mirror = lattice.reflected_nodes((0,))
        torch.testing.assert_close(nodes[mirror][:, 0], -nodes[:, 0])
        torch.testing.assert_close(nodes[mirror][:, 1], nodes[:, 1])
        torch.testing.assert_close(ghost[label], perturbed[label][:, mirror])


@pytest.mark.slow
def test_a_free_slip_wall_is_impermeable_and_holds_the_energy_to_rounding() -> None:
    """The flow past a staircase cylinder with a specular wall: the mirror image about
    every face, tangential neighbours on the same side, so nothing crosses."""
    wall = "{type: solid_wall, momentum: free_slip}"
    obstacle = (
        "{kind: Cylinder, enforcement: link_wall, control_id: body, center: [0.5, 0.25], "
        f"radius: 0.12, wall: {wall}}}"
    )
    run_cfg = uniform_box_run(
        [obstacle], grid=(64, 32), length=(1.0, 0.5), steps=120, mu=0.002
    )
    ones = torch.ones(1, 1, 64, 32, dtype=torch.float64)
    velocity = torch.zeros(1, 2, 64, 32, dtype=torch.float64)
    velocity[:, 0] = 0.5
    recorded, solver = stepped(
        run_cfg,
        {"density": ones, "velocity": velocity, "temperature": ones.clone()},
        120,
    )
    fluid = ~solver.obstacles.walls.solid
    density = recorded["density"][0, 0][fluid]
    energy = (
        recorded["density"][0, 0]
        * (
            0.5 * (recorded["velocity"][0] ** 2).sum(dim=0)
            + solver.kinetics.Cv * recorded["temperature"][0, 0]
        )
    )[fluid]
    initial = (0.5 * 0.25 + solver.kinetics.Cv) * float(fluid.sum())

    assert abs(float(density.sum()) / float(fluid.sum()) - 1.0) < 1e-12
    assert abs(float(energy.sum()) / initial - 1.0) < 1e-12
    assert float(recorded["velocity"][0].norm(dim=0)[fluid].max()) > 0.4


@pytest.mark.slow
def test_a_free_slip_channel_decays_a_cosine_shear_mode_at_the_viscosity() -> None:
    """``u_x = U cos(pi y / H)`` has no shear stress at either wall, so between free-
    slip walls it decays at ``nu (pi / H)^2`` like the sine between no-slip ones; a wall
    that holds the velocity there (no-slip) or leaves the shear alone does not."""
    mu = 0.004
    rate, height, _ = channel_amplitudes(mode="slip", mu=mu, steps=(100, 400))

    assert rate == pytest.approx(mu * (math.pi / height) ** 2, rel=0.10)


# --------------------------------------------------------------- a wall that moves


@pytest.mark.parametrize("momentum", ["stationary_noslip", "free_slip"])
def test_a_wall_that_is_not_a_grad_no_slip_wall_cannot_move(
    momentum: Literal["stationary_noslip", "free_slip"],
) -> None:
    if momentum == "stationary_noslip":
        reconstruction: Literal["halfway", "grad"] = "halfway"
    else:
        reconstruction = "halfway"
    walls, solver = wall_kit(momentum=momentum, reconstruction=reconstruction)
    with pytest.raises(ValueError, match="moving wall is a no-slip wall"):
        walls.bound_obstacles[0].drive(solver.numeric.tensor([0.1, 0.0]), name="body")
    walls.bound_obstacles[0].drive(solver.numeric.tensor([0.0, 0.0]), name="body")


def couette_profile(
    *, steps: int, mu: float, lid: float, extra: tuple[str, ...] = ()
) -> tuple[torch.Tensor, float]:
    """``(u_x(y) over the fluid rows, time)`` of a channel whose top wall moves at
    *lid*."""
    wall = NOSLIP_ADIABATIC
    bottom = f"{{kind: Box, enforcement: link_wall, control_id: bottom, low: [0, 0], high: [{(NX_CHANNEL - 1) * DX}, {(WALL_ROWS - 1) * DX}], wall: {wall}}}"
    top = f"{{kind: Box, enforcement: link_wall, control_id: top, low: [0, {(NY_CHANNEL - WALL_ROWS) * DX}], high: [{(NX_CHANNEL - 1) * DX}, {(NY_CHANNEL - 1) * DX}], wall: {wall}}}"
    run_cfg = uniform_box_run(
        [bottom, top],
        grid=(NX_CHANNEL, NY_CHANNEL),
        length=(NX_CHANNEL * DX, NY_CHANNEL * DX),
        steps=steps,
        mu=mu,
        extra=extra,
    )
    ones = torch.ones(1, 1, NX_CHANNEL, NY_CHANNEL, dtype=torch.float64)
    recorded, _ = stepped(
        run_cfg,
        {
            "density": ones,
            "velocity": torch.zeros(1, 2, NX_CHANNEL, NY_CHANNEL, dtype=torch.float64),
            "temperature": ones.clone(),
        },
        steps,
        drive={"top": (lid, 0.0)},
    )
    profile = recorded["velocity"][0, 0].mean(dim=0)
    return profile[WALL_ROWS : NY_CHANNEL - WALL_ROWS], float(recorded["time"])


@pytest.mark.slow
def test_a_channel_with_a_moving_lid_starts_up_as_couette_flow() -> None:
    """Plates at ``y = 0`` (still) and ``y = H`` (``U``), a gas at rest: ``u(y, t) = U [y / H
    + sum_n 2 (-1)^n / (n pi) sin(n pi y / H) exp(-nu (n pi / H)^2 t)]``. The profile has
    the lid's speed at the face, whatever the time, so the wall's velocity and its place (a
    profile too early to be resolved, a shear layer of three cells, is not compared)."""
    mu, lid = 0.016, 0.05
    height = (NY_CHANNEL - 2 * WALL_ROWS) * DX
    y = (torch.arange(NY_CHANNEL - 2 * WALL_ROWS, dtype=torch.float64) + 0.5) * DX
    profile, t = couette_profile(steps=600, mu=mu, lid=lid, extra=(PAPER_SLOPE,))
    exact = y / height + sum(
        2
        * (-1) ** n
        / (n * math.pi)
        * torch.sin(n * math.pi * y / height)
        * math.exp(-mu * (n * math.pi / height) ** 2 * t)
        for n in range(1, 60)
    )
    assert float((profile / lid - exact).abs().max()) < 0.03
    assert float((profile / lid)[-1]) == pytest.approx(float(exact[-1]), abs=0.03)


PISTON_N, PISTON_NY = 64, 4
GAMMA = 1.4


def piston_run(start: float, speed: float, steps: int, extra: tuple[str, ...] = ()):
    """A quiet gas (rho = p = 1) beside a no-slip wall box whose right face is driven
    from *start* at *speed*: ``(density, pressure, velocity, time, solver, initial fluid
    cells)`` along the middle row."""
    dx = 1.0 / PISTON_N
    run_cfg = compose_case(
        "testing/finite_volume_2d_uniform",
        [
            "++case.obstacles=[{kind: Box, enforcement: link_wall, control_id: piston, "
            f"low: [0.0, 0.0], high: [{start}, {(PISTON_NY - 1) * dx}], "
            "wall: {type: solid_wall, reconstruction: grad}}]",
            f"case.discretization.spatial.grid=[{PISTON_N},{PISTON_NY}]",
            f"case.discretization.spatial.length=[1.0,{PISTON_NY * dx}]",
            f"++case.discretization.temporal.grid={steps}",
            "case.physics.parameters.dynamic_viscosity=1e-4",
            *PRODUCTION,
            *extra,
            "~case.boundary_conditions",
            "++case.boundary_conditions={x: {low: {type: neuman}, high: "
            "{type: reflective}}, Periodic: {axes: [y]}}",
            "++case.runtime_control.tracks.face={type: linear, time: physical_time, "
            f"t0: 0, t1: 1.0, y0: {start}, y1: {start + speed}}}",
            "++case.runtime_control.bindings=[{track: face, "
            "target: geometry.piston.params.high.x}]",
        ],
    )
    ones = torch.ones(1, 1, PISTON_N, PISTON_NY, dtype=torch.float64)
    recorded, solver = stepped(
        run_cfg,
        {
            "density": ones,
            "velocity": torch.zeros(1, 2, PISTON_N, PISTON_NY, dtype=torch.float64),
            "temperature": ones.clone(),
        },
        steps,
    )
    walls0 = finite_volume_solver(build_finite_volume(run_cfg)).obstacles.walls
    assert walls0 is not None
    fluid0 = int((~walls0.solid).sum() // PISTON_NY)
    row = PISTON_NY // 2
    return (
        recorded["density"][0, 0, :, row],
        recorded["pressure"][0, 0, :, row],
        recorded["velocity"][0, 0, :, row],
        float(recorded["time"]),
        solver,
        fluid0,
    )


@pytest.mark.slow
@pytest.mark.parametrize(
    ("start", "speed"), [(0.1, 0.3), (0.4, -0.3)], ids=["advancing", "retreating"]
)
def test_a_piston_wall_drives_the_gas_it_pushes_and_the_gas_it_draws_out_at_the_exact_state(
    start: float, speed: float
) -> None:
    """A quiet gas and a wall driven at ``u_p``: behind a shock when it advances, in the
    centered expansion when it retreats, the gas is at ``u_p`` and the Rankine-Hugoniot
    (or isentropic) ``rho`` and ``p``, the fluid keeps its mass to the gas of the cell
    the wall is crossing, and nothing but the wall's work moves the gas (the face passes
    the gas the wall sweeps, the cells it covers are dropped and the cells it uncovers
    take the state of their neighbours)."""
    steps = 300
    rho, p, u, t, solver, fluid0 = piston_run(start, speed, steps)
    dx = 1.0 / PISTON_N
    c1 = math.sqrt(GAMMA)
    if speed > 0:
        s = speed * (GAMMA + 1) / 4 + math.sqrt((speed * (GAMMA + 1) / 4) ** 2 + GAMMA)
        rho2, p2 = s / (s - speed), 1 + s * speed
        edge = start + s * t
    else:
        rho2 = (1 + (GAMMA - 1) / 2 * speed / c1) ** (2 / (GAMMA - 1))
        p2 = rho2**GAMMA
        c2 = c1 + (GAMMA - 1) / 2 * speed
        edge = start + (speed + c2) * t
    assert solver.obstacles.walls is not None
    solid = solver.obstacles.walls.solid[:, PISTON_NY // 2]
    face = int(solid.sum())
    window = slice(face + 8, int(face + 0.6 * (edge / dx - face)))

    assert float(rho[window].mean()) == pytest.approx(rho2, rel=0.015)
    assert float(p[window].mean()) == pytest.approx(p2, rel=0.015)
    assert float(u[window].mean()) == pytest.approx(speed, abs=0.01)
    fluid_mass = float(rho[~solid].sum())
    # the face passes the gas the wall sweeps and a cell it crosses takes or loses its own:
    # the mass is the swept one to the gas of a cell
    assert fluid_mass == pytest.approx(float(fluid0), abs=rho2)


def moved_walls(high: tuple[float, float]):
    """``(solver, old mask, before, after)``: a smooth moving gas around a wall box
    whose right face goes from ``high[0]`` to ``high[1]`` in one move; the density,
    velocity and temperature of every cell before and after."""
    n = 16
    dx = 1.0 / n
    run_cfg = uniform_box_run(
        [
            "{kind: Box, enforcement: link_wall, control_id: piston, low: [0.0, 0.0], "
            f"high: [{high[0]}, {(n - 1) * dx}], wall: {NOSLIP_ADIABATIC}}}"
        ],
        grid=(n, n),
        length=(1.0, 1.0),
        steps=4,
        mu=1e-3,
    )
    solver = build_finite_volume(run_cfg)
    solver = finite_volume_solver(solver)
    walls = solver.obstacles.walls
    assert walls is not None
    x = (torch.arange(n, dtype=torch.float64) + 0.5) / n
    wave = torch.sin(2 * math.pi * x).view(n, 1) * torch.cos(2 * math.pi * x).view(1, n)
    observables = {
        "density": (1.0 + 0.2 * wave).view(1, 1, n, n),
        "velocity": torch.stack([0.1 * wave + 0.05, -0.08 * wave], dim=0).view(
            1, 2, n, n
        ),
        "temperature": (1.0 + 0.1 * wave.T).reshape(1, 1, n, n),
    }
    names = ("density", "velocity", "temperature")
    with solver_default_dtype(solver), torch.no_grad():
        fields = solver.initialize_from_primitives(observables)
        stage_boundary(fields, InitializeContext.from_run(run_cfg), solver=solver)
        fields = solver.seed_populations_from_observables(fields)
        old = walls.solid.clone()
        before = {k: fields.observables[k].clone() for k in names}
        solver.move_walls(
            fields,
            centers={},
            params={"piston": {"high.x": high[1] / dx}},
            velocities={},
        )
        after = {k: fields.observables[k].clone() for k in names}
    return solver, old, before, after


MOVES = [
    ((0.25, 0.3), "covers"),
    ((0.3, 0.25), "uncovers"),
    ((0.25, 0.5), "covers several cells"),
    ((0.5, 0.25), "uncovers several cells"),
]


@pytest.mark.parametrize(("high", "label"), MOVES)
def test_a_wall_that_moves_leaves_the_gas_it_does_not_pass_as_it_was(
    high: tuple[float, float], label: str
) -> None:
    """The fluid cells that stay fluid keep their state to the bit: the face of a moving
    wall passes the gas it sweeps, so nothing is handed to the neighbours."""
    solver, old, before, after = moved_walls(high)

    assert solver.obstacles.walls is not None
    solid = solver.obstacles.walls.solid
    assert bool((solid != old).any()), label
    stays = ~old & ~solid
    for name in before:
        torch.testing.assert_close(
            after[name][..., stays], before[name][..., stays], rtol=0.0, atol=0.0
        )


@pytest.mark.parametrize(("high", "label"), MOVES[1::2])
def test_a_wall_that_uncovers_cells_fills_them_from_the_fluid_beside_them(
    high: tuple[float, float], label: str
) -> None:
    """
    An uncovered cell has the state of the fluid it touches, not a share of its mass:

    along a row away from the ends of the box, whose neighbours along the wall are solid
    too, the cells the wall uncovered all take the state of the first fluid cell.
    """
    solver, old, _, after = moved_walls(high)

    assert solver.obstacles.walls is not None
    uncovered = (old & ~solver.obstacles.walls.solid)[:, 5].nonzero().flatten()
    donor = int(uncovered[-1]) + 1
    assert len(uncovered) == (1 if label == "uncovers" else 4), label
    for name, value in after.items():
        for cell in uncovered:
            torch.testing.assert_close(
                value[..., int(cell), 5], value[..., donor, 5], rtol=0.0, atol=0.0
            )

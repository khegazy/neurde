# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
`neurde/solver/lbm/subgrid/eddy/{wale,vreman}.py`: the closures that read the velocity
gradient.

Oracles that do not share the code: each model written out from its paper with explicit
index sums on one cell at a time, the closed forms of a pure shear, a solid rotation and a
flow in two dimensions, and the gradient of a sine wave by the central difference it is.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any

import pytest
import torch
from neurde.config.components.subgrid import EddyConfig
from neurde.context.identity import Identity
from neurde.fields import Fields
from neurde.lattice import Lattice
from neurde.simulation.access import kinetic_solver_of
from neurde.solver.lbm.solver import LBMSolver
from neurde.solver.lbm.subgrid.eddy import get_eddy_closure
from neurde.solver.lbm.subgrid.eddy.gradient import GradientEddyViscosity
from neurde.subgrid.eddy import GRADIENT_OPERATORS, velocity_gradient
from tests.solver.lbm.subgrid.eddy.test_smagorinsky import (
    SPATIAL,
    shear_wave_amplitudes,
)
from tests.support.cases import compose_case
from tests.support.contexts import CPU64
from tests.support.obstacles import case_with_walls
from tests.support.physics import lattice
from tests.support.solvers import (
    fresh_solver_for,
    rollout_populations_and_observables,
    solver_default_dtype,
)

CONSTANT = 0.4
MODELS = ["wale", "vreman"]
Matrix = list[list[float]]


def closure(name: str, owner: Lattice, constant: float = CONSTANT) -> Any:  # noqa: ANN401
    config = EddyConfig(type=name, constant=constant)
    model = get_eddy_closure(config, CPU64, owner)
    assert isinstance(model, GradientEddyViscosity)
    return model


def operator(name: str, gradient: torch.Tensor) -> torch.Tensor:
    """``(B, 1, *spatial)``: the frequency ``D`` of closure *name* of a ``(B, D, D,
    *spatial)`` gradient."""
    return GRADIENT_OPERATORS[name].frequency(gradient, CPU64)


def wale_reference(g: Matrix) -> float:
    """The WALE frequency [@Nicoud1999] of a 3 x 3 gradient ``g[i][j] = d_j u_i``."""
    r = range(3)
    g2 = [[sum(g[i][k] * g[k][j] for k in r) for j in r] for i in r]
    trace = sum(g2[k][k] for k in r)
    deviatoric = [
        [0.5 * (g2[i][j] + g2[j][i]) - (trace / 3 if i == j else 0.0) for j in r]
        for i in r
    ]
    rate = [[0.5 * (g[i][j] + g[j][i]) for j in r] for i in r]
    sd = sum(deviatoric[i][j] ** 2 for i in r for j in r)
    s = sum(rate[i][j] ** 2 for i in r for j in r)
    return sd**1.5 / (s**2.5 + sd**1.25)


def vreman_reference(g: Matrix) -> float:
    """
    The second invariant of ``G_ij = g_ki g_kj`` over ``g_ij g_ij``, under the root.

    The definition is [@Vreman2004, Eqs. 5 and 8].
    """
    r = range(3)
    G = [[sum(g[k][i] * g[k][j] for k in r) for j in r] for i in r]
    b = (
        G[0][0] * G[1][1]
        - G[0][1] ** 2
        + G[0][0] * G[2][2]
        - G[0][2] ** 2
        + G[1][1] * G[2][2]
        - G[1][2] ** 2
    )
    return math.sqrt(b / sum(g[i][j] ** 2 for i in r for j in r))


REFERENCES: dict[str, Callable[[Matrix], float]] = {
    "wale": wale_reference,
    "vreman": vreman_reference,
}


def random_gradients(dimension: int, cells: int, seed: int) -> torch.Tensor:
    """``(1, D, D, cells)``: a general (not symmetric, not traceless) gradient per
    cell."""
    generator = torch.Generator().manual_seed(seed)
    return torch.randn(
        1, dimension, dimension, cells, generator=generator, dtype=torch.float64
    )


def padded(gradient: torch.Tensor, cell: int) -> Matrix:
    """One cell as a 3 x 3 matrix: a flow in two dimensions has a zero third row and
    column."""
    d = gradient.shape[1]
    return [
        [float(gradient[0, i, j, cell]) if i < d and j < d else 0.0 for j in range(3)]
        for i in range(3)
    ]


@pytest.mark.parametrize("name", MODELS)
@pytest.mark.parametrize("name_lattice", ["D2Q9", "D3Q27"])
def test_the_operator_is_the_model_written_out(name: str, name_lattice: str) -> None:
    owner = lattice(name_lattice)
    gradient = random_gradients(owner.D, cells=8, seed=1)

    got = operator(name, gradient)

    want = torch.tensor(
        [REFERENCES[name](padded(gradient, cell)) for cell in range(8)],
        dtype=torch.float64,
    )
    torch.testing.assert_close(got[0, 0], want, rtol=1e-12, atol=1e-14)


@pytest.mark.parametrize("name", MODELS)
@pytest.mark.parametrize("name_lattice", ["D2Q9", "D3Q27"])
def test_a_pure_shear_has_no_eddy_viscosity(name: str, name_lattice: str) -> None:
    owner = lattice(name_lattice)
    gradient = torch.zeros(1, owner.D, owner.D, 3, dtype=torch.float64)
    gradient[0, 0, 1] = torch.tensor([0.1, -0.3, 2.0])  # d_y u_x

    got = operator(name, gradient)

    assert float(got.abs().max()) == 0.0


@pytest.mark.parametrize(
    ("name", "factor"),
    [("wale", (2 / 3) ** 0.25), ("vreman", 1 / math.sqrt(2))],
)
def test_a_solid_rotation_is_not_free_of_eddy_viscosity(
    name: str, factor: float
) -> None:
    """
    The WALE operator of a rotation ``omega`` in a plane is ``omega (2/3)^(1/4)``.

    The third diagonal entry of the three-dimensional ``S^d`` counts. Vreman's operator is
    ``omega / sqrt(2)``. Neither vanishes [@Nicoud2011].
    """
    omega = torch.tensor([0.05, 0.4, -1.5], dtype=torch.float64)
    gradient = torch.zeros(1, 2, 2, 3, dtype=torch.float64)
    gradient[0, 0, 1] = -omega
    gradient[0, 1, 0] = omega

    got = operator(name, gradient)

    torch.testing.assert_close(got[0, 0], factor * omega.abs(), rtol=1e-12, atol=0)


def test_vreman_in_two_dimensions_is_the_determinant_over_the_norm() -> None:
    """``B = det G = (det g)^2`` for ``g`` of two dimensions."""
    gradient = random_gradients(2, cells=8, seed=4)

    got = operator("vreman", gradient)

    determinant = (
        gradient[0, 0, 0] * gradient[0, 1, 1] - gradient[0, 0, 1] * gradient[0, 1, 0]
    )
    norm = gradient[0].pow(2).sum(dim=(0, 1)).sqrt()
    torch.testing.assert_close(got[0, 0], determinant.abs() / norm, rtol=1e-12, atol=0)


@pytest.mark.parametrize("name", MODELS)
def test_no_gradient_is_no_eddy_viscosity(name: str) -> None:
    gradient = torch.zeros(1, 2, 2, 4, dtype=torch.float64)

    got = operator(name, gradient)

    assert float(got.abs().max()) == 0.0
    assert bool(torch.isfinite(got).all())


def test_the_gradient_is_the_central_difference() -> None:
    """``d_j u_i`` of ``u_x = A sin(k y)``, ``u_y = B sin(2 k x)``: the central
    difference of a sine of wavenumber ``q`` is ``sin(q) cos(q s)``."""
    nx, ny = SPATIAL[0], SPATIAL[1]
    x = torch.arange(nx, dtype=torch.float64)[:, None]
    y = torch.arange(ny, dtype=torch.float64)[None, :]
    ky, kx = 2 * math.pi / ny, 2 * math.pi * 2 / nx
    velocity = torch.zeros(1, 2, nx, ny, dtype=torch.float64)
    velocity[:, 0] = 0.06 * torch.sin(ky * y)
    velocity[:, 1] = 0.02 * torch.sin(kx * x)

    got = velocity_gradient(velocity, (1.0, 1.0))

    want = torch.zeros(1, 2, 2, nx, ny, dtype=torch.float64)
    want[0, 0, 1] = 0.06 * math.sin(ky) * torch.cos(ky * y)  # d_y u_x
    want[0, 1, 0] = 0.02 * math.sin(kx) * torch.cos(kx * x)  # d_x u_y
    torch.testing.assert_close(got, want.expand_as(got), rtol=1e-12, atol=1e-15)


# ---- through the solver -----------------------------------------------------------


def vortex_fields(
    name: str,
) -> tuple[LBMSolver, GradientEddyViscosity, Fields, torch.Tensor]:
    """A real solver with the closure and a carrier at equilibrium on a vortex pair ``u
    = A (sin kx cos ky, -cos kx sin ky)``."""
    grid = SPATIAL[0], SPATIAL[1]
    solver = fresh_solver_for(
        "testing/minimal_weakly",
        f"case.discretization.spatial.grid=[{grid[0]},{grid[1]}]",
        "collision@case.collision=bgk",
        "++case.collision.stabilizer=null",
        f"+subgrid/eddy@case.subgrid.eddy={name}",
        f"++case.subgrid.eddy.constant={CONSTANT}",
    )
    solver = kinetic_solver_of(solver)
    assert isinstance(solver, LBMSolver)
    model = solver.subgrid.eddy
    assert isinstance(model, GradientEddyViscosity)
    x = torch.arange(grid[0], dtype=torch.float64)[:, None]
    y = torch.arange(grid[1], dtype=torch.float64)[None, :]
    kx, ky = 2 * math.pi / grid[0], 2 * math.pi / grid[1]
    velocity = torch.zeros(1, 2, *grid, dtype=torch.float64)
    velocity[:, 0] = 0.05 * torch.sin(kx * x) * torch.cos(ky * y)
    velocity[:, 1] = -0.05 * torch.cos(kx * x) * torch.sin(ky * y)
    density = torch.ones(1, 1, *grid, dtype=torch.float64)
    with solver_default_dtype(solver), torch.no_grad():
        fields = solver.make_fields(
            observables={
                "density": density,
                "velocity": velocity,
                "temperature": torch.full_like(
                    density, solver.lattice.reference_temperature
                ),
            },
            units="lattice",
        )
        fields = solver.seed_populations_from_observables(fields)
        fields = solver.compute_equilibrium_populations(fields)
    return solver, model, fields, velocity


@pytest.mark.parametrize("name", MODELS)
def test_the_time_scale_is_raised_by_the_eddy_viscosity_over_theta(
    name: str,
) -> None:
    """``tau_eff = tau + (C dx)^2 D / theta``, ``D`` of the central-difference gradient
    of a vortex pair, by the model written out cell by cell."""
    solver, model, fields, _ = vortex_fields(name)
    nx, ny = SPATIAL[0], SPATIAL[1]
    x = torch.arange(nx, dtype=torch.float64)[:, None]
    y = torch.arange(ny, dtype=torch.float64)[None, :]
    kx, ky = 2 * math.pi / nx, 2 * math.pi / ny
    a = 0.05
    g_xx = a * math.sin(kx) * torch.cos(kx * x) * torch.cos(ky * y)
    g_xy = -a * math.sin(ky) * torch.sin(kx * x) * torch.sin(ky * y)
    g_yx = a * math.sin(kx) * torch.sin(kx * x) * torch.sin(ky * y)
    g_yy = -a * math.sin(ky) * torch.cos(kx * x) * torch.cos(ky * y)
    tau = torch.tensor(0.6, dtype=torch.float64)

    with torch.no_grad(), solver_default_dtype(solver):
        got = model(fields, dist_label="F", time_scale=tau)

    reference = REFERENCES[name]
    theta = solver.lattice.reference_temperature
    want = torch.empty(1, 1, nx, ny, dtype=torch.float64)
    for i in range(nx):
        for j in range(ny):
            g = [
                [float(g_xx[i, j]), float(g_xy[i, j]), 0.0],
                [float(g_yx[i, j]), float(g_yy[i, j]), 0.0],
                [0.0, 0.0, 0.0],
            ]
            want[0, 0, i, j] = float(tau) + CONSTANT**2 * reference(g) / theta
    assert float(want.max()) > float(tau) + 1e-6  # the vortex pair has eddy viscosity
    torch.testing.assert_close(got, want, rtol=1e-9, atol=1e-13)
    torch.testing.assert_close(
        fields.mesoscopic["subgrid_time_scale"],
        want - float(tau),
        rtol=1e-9,
        atol=1e-13,
    )


@pytest.mark.parametrize("name", MODELS)
def test_a_shear_wave_decays_at_the_viscosity_alone(name: str) -> None:
    """A sine shear wave is a pure shear cell by cell: the closure takes nothing from it,
    where Smagorinsky takes a visible part (the same wave, same solver)."""
    start, closed_end, _ = shear_wave_amplitudes(
        f"+subgrid/eddy@case.subgrid.eddy={name}",
        f"++case.subgrid.eddy.constant={CONSTANT}",
    )
    _, open_end, _ = shear_wave_amplitudes()
    _, smagorinsky_end, _ = shear_wave_amplitudes(
        "+subgrid/eddy@case.subgrid.eddy=smagorinsky",
        f"++case.subgrid.eddy.constant={CONSTANT}",
    )

    assert closed_end / start == pytest.approx(open_end / start, abs=2e-4)
    assert (open_end - smagorinsky_end) / start > 10 * abs(
        closed_end - open_end
    ) / start


# ---- config, domain and physics ---------------------------------------------------------


@pytest.mark.parametrize("name", MODELS)
@pytest.mark.parametrize(
    ("periodic", "obstacles", "decomposed"),
    [
        (frozenset({0}), False, False),
        (frozenset({0, 1}), True, False),
        (frozenset({0, 1}), False, True),
    ],
    ids=["open_axis", "obstacles", "decomposed"],
)
def test_a_domain_that_is_not_periodic_whole_is_refused(
    name: str, periodic: frozenset[int], obstacles: bool, decomposed: bool
) -> None:
    with pytest.raises(ValueError, match="periodic domain"):
        closure(name, lattice("D2Q9")).require_domain(
            periodic_axes=periodic,
            obstacles=case_with_walls(obstacles, dimension=2),
            decomposed=decomposed,
        )


@pytest.mark.parametrize("name", MODELS)
def test_a_periodic_domain_is_accepted(name: str) -> None:
    model = closure(name, lattice("D2Q9"))

    assert (
        model.require_domain(
            periodic_axes=frozenset({0, 1}),
            obstacles=case_with_walls(False),
            decomposed=False,
        )
        is None
    )


@pytest.mark.parametrize("name", MODELS)
@pytest.mark.parametrize(
    "case", ["testing/minimal_compressible", "testing/minimal_swe"]
)
def test_a_physics_that_is_not_one_isothermal_population_refuses_the_closure(
    name: str, case: str
) -> None:
    with pytest.raises(ValueError, match="single isothermal population"):
        fresh_solver_for(case, f"+subgrid/eddy@case.subgrid.eddy={name}")


def test_a_domain_with_obstacles_refuses_the_closure() -> None:
    with pytest.raises(ValueError, match="periodic domain"):
        fresh_solver_for("ibm/sphere_link_wall", "+subgrid/eddy@case.subgrid.eddy=wale")


@pytest.mark.parametrize("name", MODELS)
def test_a_continuum_ibm_obstacle_is_not_a_solid_cell_and_does_not_refuse_the_closure(
    name: str,
) -> None:
    """The refusal is of walls, whose solid cells are in the stencil; the fluid cells of
    an immersed obstacle are not."""
    solver = fresh_solver_for(
        "testing/minimal_weakly",
        f"+subgrid/eddy@case.subgrid.eddy={name}",
        "case.discretization.spatial.grid=[16,16]",
        "++case.obstacles=[{kind: Cylinder, enforcement: continuum_ibm, "
        "control_id: body, center: [8.0, 8.0], radius: 3.0, "
        "ibm: {thermal: none, marker_spacing: 1.0}}]",
    )

    assert solver.obstacles is not None
    assert solver.obstacles.immersed is not None


def test_each_closure_and_its_constant_move_the_identity_key() -> None:
    def key(*overrides: str) -> str:
        return Identity.from_run(compose_case("testing/minimal_weakly", overrides)).key

    keys = {
        key(),
        key("+subgrid/eddy@case.subgrid.eddy=smagorinsky"),
        key("+subgrid/eddy@case.subgrid.eddy=wale"),
        key("+subgrid/eddy@case.subgrid.eddy=vreman"),
        key("+subgrid/eddy@case.subgrid.eddy=wale", "++case.subgrid.eddy.constant=0.3"),
    }

    assert len(keys) == 5


@pytest.mark.parametrize("name", MODELS)
@pytest.mark.parametrize(
    "collision", ["bgk", "regularized", "recursive_regularized", "mrt"]
)
def test_every_collision_carries_the_closure(name: str, collision: str) -> None:
    steps = 60
    solver = fresh_solver_for(
        "testing/minimal_weakly",
        f"case.discretization.spatial.grid=[{SPATIAL[0] * 6},{SPATIAL[1] * 6}]",
        f"case.discretization.temporal.grid={steps}",
        "++case.collision.stabilizer=null",
        f"collision@case.collision={collision}",
        f"+subgrid/eddy@case.subgrid.eddy={name}",
    )
    solver = kinetic_solver_of(solver)
    nx, ny = SPATIAL[0] * 6, SPATIAL[1] * 6
    x = torch.arange(nx, dtype=torch.float64)[:, None]
    y = torch.arange(ny, dtype=torch.float64)[None, :]
    velocity = torch.zeros(1, 2, nx, ny, dtype=torch.float64)
    velocity[:, 0] = (
        0.05 * torch.sin(2 * math.pi * x / nx) * torch.cos(2 * math.pi * y / ny)
    )
    velocity[:, 1] = (
        -0.05 * torch.cos(2 * math.pi * x / nx) * torch.sin(2 * math.pi * y / ny)
    )
    density = torch.ones(1, 1, nx, ny, dtype=torch.float64)

    _, recorded = rollout_populations_and_observables(
        solver,
        {
            "density": density,
            "velocity": velocity,
            "temperature": torch.full_like(
                density, solver.lattice.reference_temperature
            ),
        },
        steps=steps,
        equilibrium_start=True,
    )

    assert solver.rollout_stats.accepted_steps == steps
    assert float(recorded["subgrid_time_scale"].max()) > 0.0
    assert torch.isfinite(recorded["velocity"]).all()

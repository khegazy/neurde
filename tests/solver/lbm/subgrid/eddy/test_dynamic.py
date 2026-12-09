# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
`neurde/solver/lbm/subgrid/eddy/dynamic.py`: the local dynamic gradient Smagorinsky model
[@Rozema2022].

Oracles that do not share the code: the model written out cell by cell with `numpy` shifts
(the Germano identity, the filters, the clip), its leading-order behaviour for a smooth
three-dimensional flow, derived here from the Taylor expansion of the test filter (the
constant approaches it at second order in the wavenumber), and the symmetries the
model has: independence of the amplitude of the flow, of a uniform velocity, and of a reflection.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch
from neurde.config.components.subgrid import EddyConfig
from neurde.context.identity import Identity
from neurde.fields import Fields
from neurde.lattice import Lattice
from neurde.simulation.access import kinetic_solver_of
from neurde.solver.lbm.solver import LBMSolver
from neurde.solver.lbm.subgrid.eddy import get_eddy_closure
from neurde.solver.lbm.subgrid.eddy.dynamic import (
    DynamicGradientSmagorinsky,
)
from neurde.subgrid import eddy
from neurde.subgrid.eddy import TEST_FILTER_RATIO, dynamic_constant
from pydantic import ValidationError
from tests.support.cases import compose_case
from tests.support.contexts import CPU64
from tests.support.obstacles import case_with_walls
from tests.support.physics import lattice
from tests.support.solvers import (
    fresh_solver_for,
    rollout_populations_and_observables,
    solver_default_dtype,
)

NAME = "dynamic_gradient_smagorinsky"
ALPHA = 2.0
"""The width of the grid filter and the test filter in turn over the spacing: the value of the
paper, which the tests state themselves instead of reading it off the model."""
WEAKLY = "testing/minimal_weakly"
GRID = (10, 12)
Field = list[np.ndarray]
"""``D`` arrays of the spatial shape: the components of a velocity."""


def closure(owner: Lattice) -> DynamicGradientSmagorinsky:
    model = get_eddy_closure(EddyConfig(type=NAME), CPU64, owner)
    assert isinstance(model, DynamicGradientSmagorinsky)
    return model


def constant_of(velocity: Field, owner: Lattice) -> tuple[np.ndarray, np.ndarray]:
    """``(C, |grad u|)`` of the closure, as arrays of the spatial shape."""
    batch = torch.tensor(np.stack(velocity), dtype=torch.float64).unsqueeze(0)
    constant, norm = dynamic_constant(batch, (1.0,) * owner.D)
    return constant[0, 0].numpy(), norm[0, 0].numpy()


def central(f: np.ndarray, axis: int) -> np.ndarray:
    return (np.roll(f, -1, axis) - np.roll(f, 1, axis)) / 2


def box(f: np.ndarray) -> np.ndarray:
    """The second-order central box of twice the spacing: ``(1/4, 1/2, 1/4)`` per axis."""
    for axis in range(f.ndim):
        f = 0.25 * np.roll(f, 1, axis) + 0.5 * f + 0.25 * np.roll(f, -1, axis)
    return f


def reference(
    velocity: Field, *, deviatoric: bool = True
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    ``(C, raw, |grad u|)`` by the Germano identity written out component by component:

    ``raw`` is the quotient before the clip at zero.
    """
    d = len(velocity)
    r = range(d)
    g = [[central(velocity[i], j) for j in r] for i in r]
    norm = np.sqrt(2 * sum(g[i][j] ** 2 for i in r for j in r))
    filtered = [box(velocity[i]) for i in r]
    g_filtered = [[central(filtered[i], j) for j in r] for i in r]
    norm_filtered = np.sqrt(2 * sum(g_filtered[i][j] ** 2 for i in r for j in r))
    leonard = [
        [box(velocity[i] * velocity[j]) - filtered[i] * filtered[j] for j in r]
        for i in r
    ]
    model = [
        [
            -2 * ALPHA**2 * norm_filtered * g_filtered[i][j] + 2 * box(norm * g[i][j])
            for j in r
        ]
        for i in r
    ]
    if deviatoric:
        for tensor in (leonard, model):
            trace = sum(tensor[k][k] for k in r)
            for k in r:
                tensor[k][k] = tensor[k][k] - trace / d
    numerator = sum(leonard[i][j] * model[i][j] for i in r for j in r)
    denominator = sum(model[i][j] ** 2 for i in r for j in r)
    raw = numerator / denominator
    return np.maximum(raw, 0.0), raw, norm


def random_flow(shape: tuple[int, ...], seed: int, amplitude: float = 0.05) -> Field:
    generator = np.random.default_rng(seed)
    return [amplitude * generator.standard_normal(shape) for _ in shape]


def streamfunction_flow(shape: tuple[int, int], seed: int) -> Field:
    """``u = (d_y psi, -d_x psi)`` by the central difference: its discrete divergence is
    zero, since the two central differences commute."""
    psi = box(box(np.random.default_rng(seed).standard_normal(shape)))
    return [0.5 * central(psi, 1), -0.5 * central(psi, 0)]


def test_the_widths_of_the_two_filters_in_turn_are_twice_the_spacing() -> None:
    assert TEST_FILTER_RATIO == ALPHA


# ---- the filter ------------------------------------------------------------------------


def test_the_test_filter_is_a_quarter_a_half_and_a_quarter_on_each_axis() -> None:
    delta = torch.zeros(1, 7, 7, dtype=torch.float64)
    delta[0, 3, 3] = 1.0

    got = eddy.test_filter(delta, 2)

    want = np.outer([0.25, 0.5, 0.25], [0.25, 0.5, 0.25])
    np.testing.assert_allclose(got[0, 2:5, 2:5].numpy(), want, atol=1e-15)
    assert float(got.sum()) == pytest.approx(1.0)


def test_the_test_filter_damps_a_wave_by_cos_squared_of_half_its_wavenumber() -> None:
    n = 16
    q = 2 * math.pi * 3 / n
    x = torch.arange(n, dtype=torch.float64)
    wave = torch.sin(q * x)[None, :, None] * torch.ones(1, n, n, dtype=torch.float64)

    got = eddy.test_filter(wave, 2)

    torch.testing.assert_close(got, math.cos(q / 2) ** 2 * wave, rtol=1e-12, atol=1e-14)


# ---- the model written out ----------------------------------------------------------------


@pytest.mark.parametrize(
    ("name", "shape"), [("D2Q9", GRID), ("D3Q27", (6, 7, 8))], ids=["2d", "3d"]
)
def test_the_constant_is_the_germano_identity_written_out(
    name: str, shape: tuple[int, ...]
) -> None:
    velocity = random_flow(shape, seed=1)

    got, norm = constant_of(velocity, lattice(name))
    want, raw, want_norm = reference(velocity)

    np.testing.assert_allclose(norm, want_norm, rtol=1e-12)
    np.testing.assert_allclose(got, want, rtol=1e-9, atol=1e-12)
    assert (raw > 0.01).any() and (raw < -0.01).any()  # both signs are in the sample


def test_a_negative_constant_is_clipped_to_zero() -> None:
    velocity = random_flow(GRID, seed=2)

    got, _ = constant_of(velocity, lattice("D2Q9"))
    _, raw, _ = reference(velocity)

    assert (raw < 0).sum() > 10
    assert float(got.min()) == 0.0
    assert np.all(got[raw < 0] == 0.0)


def test_the_contraction_is_over_the_deviatoric_parts_of_a_flow_that_has_divergence() -> (
    None
):
    """A weakly compressible flow has divergence; the eddy-viscosity model says nothing
    of the isotropic part of the stress, so it is left out of the identity."""
    velocity = random_flow(GRID, seed=3)

    got, _ = constant_of(velocity, lattice("D2Q9"))
    deviatoric, _, _ = reference(velocity, deviatoric=True)
    full, _, _ = reference(velocity, deviatoric=False)

    np.testing.assert_allclose(got, deviatoric, rtol=1e-9, atol=1e-12)
    assert float(np.abs(got - full).max()) > 1e-3


def test_a_flow_without_divergence_gives_the_papers_contraction_too() -> None:
    """
    Their Eq.

    32 contracts the full tensors: for a solenoidal flow (where the trace
    of the model tensor is zero) it is the same.
    """
    velocity = streamfunction_flow(GRID, seed=4)

    got, _ = constant_of(velocity, lattice("D2Q9"))
    full, raw, _ = reference(velocity, deviatoric=False)

    np.testing.assert_allclose(got, full, rtol=1e-9, atol=1e-12)
    assert float(np.abs(raw).max()) > 0.0


# ---- the symmetries ------------------------------------------------------------------------


@pytest.mark.parametrize("scale", [1e-4, 3.0])
def test_the_constant_does_not_depend_on_the_amplitude_of_the_flow(
    scale: float,
) -> None:
    """``L`` and ``M'`` are both quadratic in ``u``: no floor acts on a small
    gradient."""
    velocity = random_flow(GRID, seed=5)
    base, _ = constant_of(velocity, lattice("D2Q9"))

    got, _ = constant_of([scale * component for component in velocity], lattice("D2Q9"))

    np.testing.assert_allclose(got, base, rtol=1e-8, atol=1e-12)
    assert float(base.max()) > 0.1


def test_a_uniform_velocity_added_to_the_flow_changes_nothing() -> None:
    """The Leonard tensor and the gradients are Galilean invariant."""
    velocity = random_flow(GRID, seed=6)
    base, base_norm = constant_of(velocity, lattice("D2Q9"))

    got, norm = constant_of([velocity[0] + 0.3, velocity[1] - 0.2], lattice("D2Q9"))

    np.testing.assert_allclose(got, base, rtol=1e-6, atol=1e-9)
    np.testing.assert_allclose(norm, base_norm, rtol=1e-12)


def test_a_reflection_of_the_flow_reflects_the_constant() -> None:
    velocity = random_flow(GRID, seed=7)
    base, _ = constant_of(velocity, lattice("D2Q9"))

    def mirrored(f: np.ndarray) -> np.ndarray:
        return np.roll(np.flip(f, 0), 1, 0)

    got, _ = constant_of(
        [-mirrored(velocity[0]), mirrored(velocity[1])], lattice("D2Q9")
    )

    np.testing.assert_allclose(got, mirrored(base), rtol=1e-9, atol=1e-12)


@pytest.mark.parametrize("name", ["D2Q9", "D3Q27"])
def test_a_flow_at_rest_or_uniform_has_no_constant(name: str) -> None:
    shape = GRID if name == "D2Q9" else (4, 5, 6)

    at_rest, _ = constant_of([np.zeros(shape) for _ in shape], lattice(name))
    uniform, _ = constant_of(
        [np.full(shape, 0.05 * (i + 1)) for i in range(len(shape))], lattice(name)
    )

    for got in (at_rest, uniform):
        assert np.isfinite(got).all()
        assert float(np.abs(got).max()) == 0.0


# ---- the leading order ---------------------------------------------------------------------


def abc_like_flow(n: int) -> tuple[Field, np.ndarray]:
    """A smooth solenoidal flow of three components, ``u = (A sin z + C cos y, B sin x +
    A cos z, C sin y + B cos x)`` with a different wavenumber on each axis, scaled to
    the same gradient on every grid, and its exact gradient ``g[i][j] = d_j u_i``."""
    x, y, z = np.meshgrid(*([np.arange(n)] * 3), indexing="ij")
    kx, ky, kz = (2 * math.pi * m / n for m in (1, 2, 3))
    a, b, c = 1.0, 0.7, 0.4
    big_x, big_y, big_z = kx * x + 0.3, ky * y + 1.1, kz * z + 0.7
    velocity = [
        a * np.sin(big_z) + c * np.cos(big_y),
        b * np.sin(big_x) + a * np.cos(big_z),
        c * np.sin(big_y) + b * np.cos(big_x),
    ]
    g = np.zeros((3, 3, n, n, n))
    g[0, 1], g[0, 2] = -c * ky * np.sin(big_y), a * kz * np.cos(big_z)
    g[1, 0], g[1, 2] = b * kx * np.cos(big_x), -a * kz * np.sin(big_z)
    g[2, 1], g[2, 0] = c * ky * np.cos(big_y), -b * kx * np.sin(big_x)
    scale = 0.05 / kx
    return [scale * component for component in velocity], scale * g


def leading_order(g: np.ndarray) -> np.ndarray:
    """What the model's constant tends to for a smooth flow with no divergence, from the
    Taylor expansion of the filter: ``f~ = f + f''/4`` (variance 1/2) gives
    ``L_ij = (1/2) d_k u_i d_k u_j`` and the two filters of ``M'`` give
    ``M'_ij = -2 (alpha^2 - 1) |grad u| d_j u_i``, so
    ``C = -(1/2) (g g^T)_ij g_ij / ((alpha^2 - 1) |grad u|^3)``."""
    norm = np.sqrt(2 * (g**2).sum(axis=(0, 1)))
    contraction = (np.einsum("ik...,jk...->ij...", g, g) * g).sum(axis=(0, 1))
    return -0.5 * contraction / ((ALPHA**2 - 1) * norm**3)


def test_the_constant_approaches_its_leading_order_at_second_order_in_the_wavenumber() -> (
    None
):
    """In two dimensions that leading term is zero for any flow with no divergence (the
    contraction is ``tr(g g^T g^T)``, zero for a traceless ``2 x 2``): a three-
    dimensional flow is needed to see it."""
    errors = []
    for n in (32, 64):
        velocity, g = abc_like_flow(n)
        got, _ = constant_of(velocity, lattice("D3Q27"))
        limit = leading_order(g)
        where = limit > 0.3 * limit.max()
        errors.append(
            float(np.median(np.abs(got - np.maximum(limit, 0))[where] / limit[where]))
        )

    assert errors[1] < 0.1
    assert errors[0] / errors[1] > 3.5  # a factor of four for half the wavenumber


def test_the_leading_order_is_zero_in_two_dimensions() -> None:
    n = 48
    k = 2 * math.pi / n
    x, y = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
    psi_xy, psi_yy, psi_xx = (
        np.cos(k * x) * np.cos(2 * k * y),
        np.sin(k * x),
        np.cos(k * x),
    )
    g = np.zeros((2, 2, n, n))
    g[0, 0], g[0, 1] = k * k * psi_xy, k * k * psi_yy
    g[1, 0], g[1, 1] = -k * k * psi_xx, -k * k * psi_xy

    assert float(np.abs(leading_order(g)).max()) < 1e-15


# ---- through the solver -----------------------------------------------------------


def solver_with_closure(
    *overrides: str,
) -> tuple[LBMSolver, DynamicGradientSmagorinsky]:
    solver = fresh_solver_for(
        WEAKLY,
        f"case.discretization.spatial.grid=[{GRID[0]},{GRID[1]}]",
        "collision@case.collision=bgk",
        "++case.collision.stabilizer=null",
        f"+subgrid/eddy@case.subgrid.eddy={NAME}",
        *overrides,
    )
    solver = kinetic_solver_of(solver)
    assert isinstance(solver, LBMSolver)
    assert isinstance(solver.subgrid.eddy, DynamicGradientSmagorinsky)
    return solver, solver.subgrid.eddy


def equilibrium_carrier(solver: LBMSolver, velocity: Field) -> Fields:
    density = torch.ones(1, 1, *GRID, dtype=torch.float64)
    with solver_default_dtype(solver), torch.no_grad():
        fields = solver.make_fields(
            observables={
                "density": density,
                "velocity": torch.tensor(
                    np.stack(velocity), dtype=torch.float64
                ).unsqueeze(0),
                "temperature": torch.full_like(
                    density, solver.lattice.reference_temperature
                ),
            },
            units="lattice",
        )
        fields = solver.seed_populations_from_observables(fields, settle=False)
        return solver.compute_equilibrium_populations(fields)


def test_the_time_scale_is_raised_by_twice_the_constant_times_the_gradient_over_theta() -> (
    None
):
    """``tau_eff = tau + 2 C |grad u| / theta``, with ``C`` from the model written
    out."""
    solver, model = solver_with_closure()
    velocity = random_flow(GRID, seed=8)
    fields = equilibrium_carrier(solver, velocity)
    tau = 0.6

    with torch.no_grad():
        got = model(
            fields, dist_label="F", time_scale=torch.tensor(tau, dtype=torch.float64)
        )

    constant, _, norm = reference(velocity)
    theta = solver.lattice.reference_temperature
    want = tau + 2 * constant * norm / theta
    assert float(got.max()) > tau + 1e-6
    np.testing.assert_allclose(got[0, 0].numpy(), want, rtol=1e-9, atol=1e-12)
    np.testing.assert_allclose(
        fields.mesoscopic["subgrid_time_scale"][0, 0].numpy(),
        want - tau,
        rtol=1e-9,
        atol=1e-12,
    )
    np.testing.assert_allclose(
        fields.mesoscopic["dynamic_constant"][0, 0].numpy(),
        constant,
        rtol=1e-9,
        atol=1e-12,
    )


def test_a_shear_wave_takes_nothing() -> None:
    """``u = (f(y), 0)``: the Leonard tensor has only an ``xx`` part and ``M'`` only an
    ``xy`` one, so the identity has nothing to fit and ``C`` is zero (up to the roundoff
    of a cell whose gradient is itself zero), where Smagorinsky takes a visible part."""
    solver, model = solver_with_closure()
    y = 2 * math.pi * np.arange(GRID[1]) / GRID[1]
    velocity = [0.05 * np.sin(y)[None, :] * np.ones(GRID), np.zeros(GRID)]
    fields = equilibrium_carrier(solver, velocity)

    with torch.no_grad():
        model(fields, dist_label="F", time_scale=torch.tensor(0.6, dtype=torch.float64))

    assert float(fields.mesoscopic["subgrid_time_scale"].max()) < 1e-12


# ---- config, domain and physics ---------------------------------------------------------------


def test_the_closure_states_no_constant_and_the_others_must() -> None:
    assert EddyConfig(type=NAME).constant is None
    with pytest.raises(ValidationError, match="finds its constant from the flow"):
        EddyConfig(type=NAME, constant=0.1)
    with pytest.raises(ValidationError, match="needs a constant"):
        EddyConfig(type="wale")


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
    periodic: frozenset[int], obstacles: bool, decomposed: bool
) -> None:
    with pytest.raises(ValueError, match="periodic domain"):
        closure(lattice("D2Q9")).require_domain(
            periodic_axes=periodic,
            obstacles=case_with_walls(obstacles, dimension=2),
            decomposed=decomposed,
        )


def test_a_periodic_domain_is_accepted() -> None:
    assert (
        closure(lattice("D2Q9")).require_domain(
            periodic_axes=frozenset({0, 1}),
            obstacles=case_with_walls(False),
            decomposed=False,
        )
        is None
    )


@pytest.mark.parametrize(
    "case", ["testing/minimal_compressible", "testing/minimal_swe"]
)
def test_a_physics_that_is_not_one_isothermal_population_refuses_the_closure(
    case: str,
) -> None:
    with pytest.raises(ValueError, match="single isothermal population"):
        fresh_solver_for(case, f"+subgrid/eddy@case.subgrid.eddy={NAME}")


def test_the_preset_states_no_constant_and_moves_the_identity_key() -> None:
    def key(*overrides: str) -> str:
        return Identity.from_run(compose_case(WEAKLY, overrides)).key

    run_cfg = compose_case(WEAKLY, [f"+subgrid/eddy@case.subgrid.eddy={NAME}"])

    assert run_cfg.case.subgrid.eddy is not None
    assert run_cfg.case.subgrid.eddy.type == NAME
    assert run_cfg.case.subgrid.eddy.constant is None
    assert len({key(), key(f"+subgrid/eddy@case.subgrid.eddy={NAME}")}) == 2


@pytest.mark.parametrize(
    "collision", ["bgk", "regularized", "recursive_regularized", "mrt"]
)
def test_every_collision_carries_the_closure(collision: str) -> None:
    steps = 40
    nx, ny = 24, 20
    solver = fresh_solver_for(
        WEAKLY,
        f"case.discretization.spatial.grid=[{nx},{ny}]",
        f"case.discretization.temporal.grid={steps}",
        "++case.collision.stabilizer=null",
        f"collision@case.collision={collision}",
        f"+subgrid/eddy@case.subgrid.eddy={NAME}",
    )
    solver = kinetic_solver_of(solver)
    velocity = np.stack(random_flow((nx, ny), seed=9, amplitude=0.02))
    density = torch.ones(1, 1, nx, ny, dtype=torch.float64)

    _, recorded = rollout_populations_and_observables(
        solver,
        {
            "density": density,
            "velocity": torch.tensor(velocity, dtype=torch.float64).unsqueeze(0),
            "temperature": torch.full_like(
                density, solver.lattice.reference_temperature
            ),
        },
        steps=steps,
        equilibrium_start=True,
    )

    assert solver.rollout_stats.accepted_steps == steps
    assert float(recorded["dynamic_constant"].min()) >= 0.0
    assert float(recorded["dynamic_constant"].max()) > 0.0
    assert torch.isfinite(recorded["velocity"]).all()

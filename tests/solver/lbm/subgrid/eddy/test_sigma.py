# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The sigma model (`sigma_operator` of `neurde/subgrid/eddy.py`) and its LBM closure.

Oracles that do not share the code: the singular values from `numpy.linalg.svd` of the
gradient cell by cell, the closed form of a diagonal gradient, and the properties that
define the model [@Nicoud2011]: zero for any flow with two components (a pure shear,
a solid rotation), for an axisymmetric or isotropic expansion or contraction, unchanged by a
rotation of the gradient and homogeneous of degree one in it. The gradient is the central
difference of the velocity of the populations, as for the other gradient closures.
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
from neurde.solver.lbm.subgrid.eddy.gradient import GradientEddyViscosity
from neurde.subgrid.eddy import GRADIENT_OPERATORS
from tests.support.cases import compose_case
from tests.support.contexts import CPU64
from tests.support.obstacles import case_with_walls
from tests.support.physics import lattice
from tests.support.solvers import (
    fresh_solver_for,
    rollout_populations_and_observables,
    solver_default_dtype,
)

CONSTANT = 1.5
TGV_3D = "taylor_green_vortex/Re-1600_Ma-1en1_3d"
N = 8
"""Cells per axis of the three-dimensional boxes."""


def closure(
    owner: Lattice | None = None, constant: float = CONSTANT
) -> GradientEddyViscosity:
    config = EddyConfig(type="sigma", constant=constant)
    model = get_eddy_closure(config, CPU64, owner or lattice("D3Q27"))
    assert isinstance(model, GradientEddyViscosity)
    return model


def operator(gradient: np.ndarray, dtype: torch.dtype = torch.float64) -> np.ndarray:
    """The model's operator of ``(cells, 3, 3)`` gradients, one value per cell."""
    batch = torch.tensor(gradient, dtype=dtype).permute(1, 2, 0).unsqueeze(0)
    return GRADIENT_OPERATORS["sigma"].frequency(batch, CPU64)[0, 0].double().numpy()


def sigma_reference(gradient: np.ndarray) -> np.ndarray:
    """``s3 (s1 - s2)(s2 - s3) / s1^2`` of the singular values of each ``3 x 3``."""
    values = np.linalg.svd(gradient, compute_uv=False)  # descending
    s1, s2, s3 = values[:, 0], values[:, 1], values[:, 2]
    return s3 * (s1 - s2) * (s2 - s3) / s1**2


def norms(gradient: np.ndarray) -> np.ndarray:
    return np.sqrt((gradient**2).sum(axis=(1, 2)))


def random_gradients(cells: int, seed: int) -> np.ndarray:
    return np.random.default_rng(seed).standard_normal((cells, 3, 3))


def test_the_operator_is_the_model_written_out() -> None:
    gradient = random_gradients(500, seed=1)

    got, want = operator(gradient), sigma_reference(gradient)

    assert np.abs(got - want).max() < 1e-10 * norms(gradient).min()
    assert float(want.max()) > 0.05 * float(norms(gradient).min())  # not all near zero


def test_a_diagonal_gradient_is_its_closed_form() -> None:
    """``g = diag(a, b, c)``, ``a > b > c > 0``: ``D = c (a - b)(b - c) / a^2``."""
    a, b, c = 3.0, 1.7, 0.4
    gradient = np.diag([b, c, a])[None]

    got = operator(gradient)

    assert got[0] == pytest.approx(c * (a - b) * (b - c) / a**2, rel=1e-10)


def test_a_flow_with_two_components_has_no_eddy_viscosity() -> None:
    """A pure shear, a solid rotation, and any gradient whose third row is zero (a flow
    in a plane, however it varies in the third direction) have ``sigma_3 = 0``."""
    shear = np.zeros((3, 3, 3))
    shear[:, 0, 1] = [0.1, -0.3, 2.0]
    rotation = np.zeros((3, 3, 3))
    rotation[:, 0, 1], rotation[:, 1, 0] = (
        -np.array([0.05, 0.4, -1.5]),
        [0.05, 0.4, -1.5],
    )
    planar = random_gradients(50, seed=2)
    planar[:, 2, :] = 0.0

    for gradient in (shear, rotation, planar):
        assert np.abs(operator(gradient)).max() < 1e-6 * norms(gradient).max()


@pytest.mark.parametrize(
    "diagonal",
    [
        (1.0, 1.0, 1.0),
        (-2.0, 1.0, 1.0),
        (1.0, 1.0, -2.0),
        (2.0, 2.0, 0.5),
        (0.5, 3.0, 3.0),
    ],
    ids=[
        "isotropic",
        "axisymmetric_contraction",
        "axisymmetric_expansion",
        "s1=s2",
        "s2=s3",
    ],
)
def test_an_axisymmetric_or_isotropic_gradient_has_no_eddy_viscosity(
    diagonal: tuple[float, float, float],
) -> None:
    """Two equal singular values: ``(s1 - s2)`` or ``(s2 - s3)`` is zero."""
    gradient = np.diag(diagonal)[None]

    assert abs(operator(gradient)[0]) < 1e-6


def test_a_rotation_of_the_gradient_leaves_it_alone_and_a_scale_scales_it() -> None:
    """``D`` is a function of the singular values: ``g -> Q g P`` leaves it, ``g -> s
    g`` multiplies it by ``|s|``."""
    gradient = random_gradients(40, seed=3)
    q, _ = np.linalg.qr(np.random.default_rng(4).standard_normal((3, 3)))
    p, _ = np.linalg.qr(np.random.default_rng(5).standard_normal((3, 3)))

    base = operator(gradient)

    np.testing.assert_allclose(operator(q @ gradient @ p), base, rtol=1e-7, atol=1e-11)
    np.testing.assert_allclose(
        operator(-2.5 * gradient), 2.5 * base, rtol=1e-9, atol=1e-11
    )


@pytest.mark.parametrize(
    ("dtype", "scale", "tolerance"),
    [(torch.float64, 1e-9, 1e-9), (torch.float32, 1e-6, 2e-3)],
)
def test_the_size_of_the_gradient_is_no_guard(
    dtype: torch.dtype, scale: float, tolerance: float
) -> None:
    """A gradient in lattice units is small: ``D`` of a tiny one is the tiny multiple of
    ``D`` of the same shape, not a value pulled to zero by a floor on its square."""
    gradient = random_gradients(60, seed=6)

    small = operator(scale * gradient, dtype)
    full = operator(gradient, dtype)

    np.testing.assert_allclose(small, scale * full, rtol=tolerance, atol=1e-6 * scale)
    assert float(full.max()) > 0.1


@pytest.mark.parametrize("dtype", [torch.float64, torch.float32])
def test_no_gradient_is_no_eddy_viscosity(dtype: torch.dtype) -> None:
    got = operator(np.zeros((4, 3, 3)), dtype)

    assert np.isfinite(got).all()
    assert float(np.abs(got).max()) == 0.0


# ---- through the solver -----------------------------------------------------------


def abc_velocity() -> np.ndarray:
    """``(3, N, N, N)``: the Arnold-Beltrami-Childress flow ``u = A (sin z + cos y, sin
    x + cos z, sin y + cos x)``, which has three components in every cell."""
    x, y, z = np.meshgrid(*([2 * math.pi * np.arange(N) / N] * 3), indexing="ij")
    return 0.05 * np.stack(
        [np.sin(z) + np.cos(y), np.sin(x) + np.cos(z), np.sin(y) + np.cos(x)]
    )


def observables_of(velocity: np.ndarray, theta: float) -> dict[str, torch.Tensor]:
    """Density 1, the *velocity* ``(3, N, N, N)`` and the lattice temperature."""
    density = torch.ones(1, 1, N, N, N, dtype=torch.float64)
    return {
        "density": density,
        "velocity": torch.tensor(velocity, dtype=torch.float64).unsqueeze(0),
        "temperature": torch.full_like(density, theta),
    }


def sigma_solver(
    *overrides: str,
) -> tuple[LBMSolver, GradientEddyViscosity]:
    """A real three-dimensional solver that carries the closure."""
    solver = fresh_solver_for(
        TGV_3D,
        f"case.discretization.spatial.grid=[{N},{N},{N}]",
        "+subgrid/eddy@case.subgrid.eddy=sigma",
        f"++case.subgrid.eddy.constant={CONSTANT}",
        *overrides,
    )
    solver = kinetic_solver_of(solver)
    assert isinstance(solver, LBMSolver)
    assert isinstance(solver.subgrid.eddy, GradientEddyViscosity)
    return solver, solver.subgrid.eddy


def equilibrium_carrier(solver: LBMSolver, velocity: np.ndarray) -> Fields:
    """The carrier at equilibrium on *velocity*."""
    with solver_default_dtype(solver), torch.no_grad():
        fields = solver.make_fields(
            observables=observables_of(velocity, solver.lattice.reference_temperature),
            units="lattice",
        )
        fields = solver.seed_populations_from_observables(fields)
        return solver.compute_equilibrium_populations(fields)


def test_the_time_scale_is_raised_by_the_eddy_viscosity_over_theta() -> None:
    """``tau_eff = tau + (C dx)^2 D / theta`` with ``D`` from the central-difference
    gradient of the flow, the singular values from `numpy`."""
    solver, model = sigma_solver()
    velocity = abc_velocity()
    fields = equilibrium_carrier(solver, velocity)
    theta = solver.lattice.reference_temperature
    tau = 0.6
    gradient = np.empty((N, N, N, 3, 3))
    for i in range(3):
        for j in range(3):
            gradient[..., i, j] = (
                np.roll(velocity[i], -1, axis=j) - np.roll(velocity[i], 1, axis=j)
            ) / 2

    with torch.no_grad():
        got = model(
            fields, dist_label="F", time_scale=torch.tensor(tau, dtype=torch.float64)
        )

    want = tau + CONSTANT**2 * sigma_reference(gradient.reshape(-1, 3, 3)) / theta
    assert float(got.max()) > tau + 1e-7  # the flow has eddy viscosity
    # Where the exact ``D`` is zero (a cell whose flow has two components) it reads
    # ``sqrt(eps) |g|``: the roundoff of the smallest eigenvalue under its root.
    np.testing.assert_allclose(got[0, 0].reshape(-1).numpy(), want, rtol=0, atol=1e-8)
    np.testing.assert_allclose(
        fields.mesoscopic["subgrid_time_scale"][0, 0].reshape(-1).numpy(),
        want - tau,
        rtol=0,
        atol=1e-8,
    )


def test_a_shear_wave_takes_nothing() -> None:
    """``u_x = A sin(k y)``: a pure shear in every cell, by the central difference
    too."""
    solver, model = sigma_solver()
    velocity = np.zeros((3, N, N, N))
    velocity[0] = 0.05 * np.sin(2 * math.pi * np.arange(N) / N)[None, :, None]
    fields = equilibrium_carrier(solver, velocity)

    with torch.no_grad():
        model(fields, dist_label="F", time_scale=torch.tensor(0.6, dtype=torch.float64))

    assert float(fields.mesoscopic["subgrid_time_scale"].abs().max()) < 1e-6


# ---- config, domain and physics ---------------------------------------------------------


def test_a_lattice_of_two_dimensions_refuses_the_closure() -> None:
    """Its smallest singular value is zero there: the model would be zero in every cell."""
    with pytest.raises(ValueError, match="sigma is zero for any flow in 2 dimensions"):
        closure(lattice("D2Q9"))
    with pytest.raises(ValueError, match="sigma is zero for any flow in 2 dimensions"):
        fresh_solver_for(
            "testing/minimal_weakly", "+subgrid/eddy@case.subgrid.eddy=sigma"
        )


@pytest.mark.parametrize(
    ("periodic", "obstacles", "decomposed"),
    [
        (frozenset({0, 1}), False, False),
        (frozenset({0, 1, 2}), True, False),
        (frozenset({0, 1, 2}), False, True),
    ],
    ids=["open_axis", "obstacles", "decomposed"],
)
def test_a_domain_that_is_not_periodic_whole_is_refused(
    periodic: frozenset[int], obstacles: bool, decomposed: bool
) -> None:
    with pytest.raises(ValueError, match="periodic domain"):
        closure().require_domain(
            periodic_axes=periodic,
            obstacles=case_with_walls(obstacles, dimension=3),
            decomposed=decomposed,
        )


def test_a_periodic_domain_is_accepted() -> None:
    assert (
        closure().require_domain(
            periodic_axes=frozenset({0, 1, 2}),
            obstacles=case_with_walls(False),
            decomposed=False,
        )
        is None
    )


def test_the_preset_is_the_constant_of_the_proceedings() -> None:
    run_cfg = compose_case(TGV_3D, ["+subgrid/eddy@case.subgrid.eddy=sigma"])

    assert run_cfg.case.subgrid.eddy is not None
    assert run_cfg.case.subgrid.eddy.type == "sigma"
    assert run_cfg.case.subgrid.eddy.constant == 1.5


def test_the_closure_and_its_constant_move_the_identity_key() -> None:
    def key(*overrides: str) -> str:
        return Identity.from_run(compose_case(TGV_3D, overrides)).key

    keys = {
        key(),
        key("+subgrid/eddy@case.subgrid.eddy=wale"),
        key("+subgrid/eddy@case.subgrid.eddy=sigma"),
        key(
            "+subgrid/eddy@case.subgrid.eddy=sigma", "++case.subgrid.eddy.constant=1.35"
        ),
    }

    assert len(keys) == 4


@pytest.mark.parametrize("collision", ["bgk", "regularized", "recursive_regularized"])
def test_a_collision_carries_the_closure(collision: str) -> None:
    steps = 12
    solver, _ = sigma_solver(
        f"case.discretization.temporal.grid={steps}",
        "++case.collision.stabilizer=null",
        f"collision@case.collision={collision}",
    )

    _, recorded = rollout_populations_and_observables(
        solver,
        observables_of(abc_velocity(), solver.lattice.reference_temperature),
        steps=steps,
        equilibrium_start=True,
    )

    assert solver.rollout_stats.accepted_steps == steps
    assert float(recorded["subgrid_time_scale"].max()) > 0.0
    assert torch.isfinite(recorded["velocity"]).all()

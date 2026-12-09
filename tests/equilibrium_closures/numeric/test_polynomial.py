# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
`neurde/equilibrium_closures/numeric/polynomial.py`: the isothermal polynomial
equilibrium reproduces the moments it is constructed to match.

An equilibrium is *defined* by its moments, which makes the moment identities the one
anchor independent of how it is computed. At theta_0 the second-order expansion is
moment-exact by construction, so these are equalities, not truncation bounds.
"""

from __future__ import annotations

import pytest
import torch
from hypothesis import given, settings
from neurde.config.common.lattice import LatticeConfig
from neurde.config.components.closure import PolynomialClosure
from neurde.equilibrium_closures.numeric.polynomial import (
    Polynomial,
    compute_isothermal_polynomial_equilibrium,
)
from neurde.fields import Fields
from neurde.logging import NeurdeProcessLog
from neurde.physics_schemes.shallow_water.physics import ShallowWater
from neurde.physics_schemes.shallow_water.shifted import product_form
from neurde.simulation.access import kinetic_solver_of
from tests.support import strategies as st_k
from tests.support.configs import learned_closure_config
from tests.support.contexts import grid_context
from tests.support.mass_physics import MASS, mass_named_physics, mass_uniform_state
from tests.support.physics import lattice, physics_for
from tests.support.solvers import (
    fresh_solver_for,
    solver_default_dtype,
    solver_for,
)


@pytest.mark.property
@given(
    density=st_k.positive_tensor((1, 1, 2, 2), low=0.1, high=10.0),
    velocity=st_k.velocities((1, 2, 2, 2)),
)
@settings(max_examples=20)
def test_polynomial_equilibrium_reproduces_its_three_moments(
    density: torch.Tensor, velocity: torch.Tensor
) -> None:
    """
    The isothermal polynomial Feq matches rho, rho u, and rho u u + rho theta_0 delta.

    Note which temperature appears: the equilibrium's ``temperature`` argument is the
    LATTICE reference temperature (the sound-speed-squared of the expansion), and no gas
    constant enters: it is the athermal Maxwellian expansion of [@Qian1992], not an
    ideal-gas equation of state.
    """
    d2q9 = lattice("D2Q9")
    theta_0 = d2q9.reference_temperature
    velocities = d2q9.velocities.to(torch.float64)

    feq = compute_isothermal_polynomial_equilibrium(
        lattice=d2q9,
        density=density,
        velocity=velocity,
        temperature=torch.full_like(density, theta_0),
        dtype=torch.float64,
    )

    first = torch.tensordot(feq, velocities, dims=([1], [0])).movedim(-1, 1)
    second = torch.einsum(
        "bq...,qde->bde...", feq, d2q9.outer_product.to(torch.float64)
    )
    expected_second = torch.einsum("bd...,be...->bde...", density * velocity, velocity)
    idxs = torch.arange(2)
    expected_second[:, idxs, idxs] += density * theta_0
    torch.testing.assert_close(
        feq.sum(1, keepdim=True), density, rtol=1e-13, atol=1e-14
    )
    torch.testing.assert_close(first, density * velocity, rtol=1e-13, atol=1e-14)
    torch.testing.assert_close(second, expected_second, rtol=1e-13, atol=1e-14)


def test_the_shallow_water_polynomial_equilibrium_refuses_a_lattice_that_is_no_three_point_product() -> (
    None
):
    """
    The shallow-water equilibrium is a product of one three-node factor per axis.

    Its factor puts the moments ``1``, ``xi`` and ``zeta`` on the nodes ``0, +1, -1`` of an
    axis ([@Hosseini2025, Eq. 16]); on a velocity set that is not the tensor product of those
    nodes (D2Q16's are Gauss-Hermite abscissae) it would silently give another
    equilibrium, so the constructor raises instead.
    """
    with pytest.raises(ValueError, match="three-node factor per axis"):
        Polynomial(
            population_label="F",
            model_config=learned_closure_config(
                {"type": "polynomial", "physics_type": "swe"}, kind=PolynomialClosure
            ),
            lattice_config=LatticeConfig.model_validate({"type": "D2Q16"}),
            logger=NeurdeProcessLog.null("tests.equilibria"),
            context=grid_context((4, 4)),
        )


SWE_PARAMETERS = {"gravity": 0.04, "reference": {"height": 1.0}}


def swe_equilibrium(split: str, *, shifts: list[float] | None = None) -> Polynomial:
    """The shallow-water polynomial equilibrium, built as the solver builds it."""
    lattice_fields: dict[str, object] = {"type": "D2Q9"}
    if shifts is not None:
        lattice_fields["shifts"] = shifts
    return Polynomial(
        population_label="F",
        model_config=learned_closure_config(
            {"type": "polynomial", "physics_type": "swe"}, kind=PolynomialClosure
        ),
        lattice_config=LatticeConfig.model_validate(lattice_fields),
        logger=NeurdeProcessLog.null("tests.equilibria"),
        context=physics_for(
            ShallowWater,
            {**SWE_PARAMETERS, "pressure_split": split},
            grid=(4, 4),
        ).context,
    )


def swe_state(seed: int = 5) -> tuple[torch.Tensor, torch.Tensor]:
    generator = torch.Generator().manual_seed(seed)
    height = 1.0 + 0.05 * torch.randn(1, 1, 8, 8, generator=generator).double()
    velocity = 0.05 * torch.randn(1, 2, 8, 8, generator=generator).double()
    return height, velocity


def swe_feq(equilibrium: Polynomial, height, velocity) -> torch.Tensor:
    fields = Fields.build(
        catalog=None, dists={}, observables={"height": height, "velocity": velocity}
    )
    equilibrium.equilibrium(fields)
    return fields.dists["Feq"]


def test_the_lattice_split_equilibrium_carries_no_gravity() -> None:
    """
    Gravity enters through the physics' force, not Case A's equilibrium.

    The equilibrium is [@Hosseini2025, Eq. 22].
    """
    height, velocity = swe_state()

    feq = swe_feq(swe_equilibrium("lattice"), height, velocity)

    expected = product_form(
        height, velocity, 1 / 3 + velocity**2, lattice("D2Q9").grad_abscissae
    )
    torch.testing.assert_close(feq, expected)


def test_the_hydrostatic_split_equilibrium_carries_the_whole_pressure() -> None:
    """Case B: ``zeta = g h / 2 + u^2``, so the second moment is ``h (g h / 2 + u u)``."""
    height, velocity = swe_state()

    feq = swe_feq(swe_equilibrium("hydrostatic"), height, velocity)

    c = lattice("D2Q9").grad_abscissae.to(feq)
    second = torch.einsum("bq...,qd,qe->bde...", feq, c, c)
    expected = height.unsqueeze(1) * (
        torch.einsum("bd...,be...->bde...", velocity, velocity)
    )
    expected[:, 0, 0] += (height * 0.5 * 0.04 * height)[:, 0]
    expected[:, 1, 1] += (height * 0.5 * 0.04 * height)[:, 0]
    torch.testing.assert_close(second, expected)


def test_the_shallow_water_equilibrium_reproduces_the_lab_momentum_on_a_shifted_lattice() -> (
    None
):
    """``sum f = h`` and ``sum f c = h u`` with the lab ``c`` of a shifted D2Q9, for a
    lab velocity that is not the shift."""
    equilibrium = swe_equilibrium("lattice", shifts=[0.1, 0.0])
    height, velocity = swe_state()

    feq = swe_feq(equilibrium, height, velocity)

    c = equilibrium.lattice.velocities.to(feq)
    torch.testing.assert_close(feq.sum(dim=1, keepdim=True), height)
    torch.testing.assert_close(
        torch.einsum("bq...,qd->bd...", feq, c), height * velocity
    )


def test_the_isothermal_polynomial_equilibrium_expands_the_mass_its_physics_names() -> (
    None
):
    """The Maxwellian expansion is linear in the conserved density, so it reads the
    observable the physics declares for it: a physics that records it as ``mass`` runs
    the LBM step and holds it in a periodic box."""
    with mass_named_physics():
        solver = fresh_solver_for(
            "testing/minimal_weakly",
            "++case.discretization.spatial.grid=[16,16]",
            "++case.equilibrium_closure.F=polynomial",
            "collision=bgk",
            "++case.collision.stabilizer=null",
        )
        solver = kinetic_solver_of(solver)
        with torch.no_grad(), solver_default_dtype(solver):
            shape = tuple(solver.context.geometry.local_shape)
            like = torch.ones((1, 1, *shape), dtype=solver.numeric.dtype)
            mass, velocity = mass_uniform_state(like)
            fields = solver.seed_populations_from_observables(
                solver.make_fields(
                    dists={},
                    mesoscopic={},
                    observables={
                        MASS: mass,
                        "velocity": velocity,
                        "temperature": torch.full_like(mass, 1.0 / 3.0),
                    },
                )
            )
            final = solver(
                fields, pred_length=5, save_results=False, record_forecast=True
            )

    assert "density" not in final.observables
    per_step = final.observables[MASS].sum(dim=(0, 1, 3, 4))
    torch.testing.assert_close(per_step, torch.full_like(per_step, mass.sum().item()))


def test_the_isothermal_polynomial_equilibrium_is_refused_on_a_layer() -> None:
    """A shallow layer pins its temperature but has a celerity, not a sound speed, so
    the Maxwellian expansion would run on its height and be another fluid's: it takes
    ``physics_type: swe``."""
    with pytest.raises(ValueError, match="celerity"):
        solver_for(
            "testing/minimal_swe",
            "++case.equilibrium_closure.F.physics_type=null",
        )

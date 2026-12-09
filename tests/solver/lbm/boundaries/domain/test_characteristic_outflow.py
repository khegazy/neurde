# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The characteristic (LODI / CBC) outflow face
(`...boundaries.domain.characteristic_outflow`): the mesoscopic Dirichlet closure it
imposes, its constructor checks, and a real solver's face update.
"""

from __future__ import annotations

import pytest
import torch
from neurde.physics_schemes.compressible_fluids.parameters import (
    CompressibleFluidsPhysicsParameters,
)
from neurde.solver.lbm.boundaries.domain.characteristic_outflow import (
    CharacteristicOutflow,
    apply_mesoscopic_dirichlet,
)
from neurde.solver.lbm.boundaries.parameter_resolvers import (
    reference_ideal_gas_pressure,
    reference_length_in_cells,
)
from tests.support.contexts import CPU64
from tests.support.fields import uniform_lbm_fields
from tests.support.lbm import (
    boundary_of,
    domain_boundary,
    face_boundary_solver,
    lbm_solver,
)
from tests.support.solvers import fresh_solver_for, solver_units


def test_neep_closure_keeps_known_channels_and_adds_the_interior_non_equilibrium() -> (
    None
):
    F = torch.randn(1, 9, 4)
    Feq = torch.randn(1, 9, 4)
    F_int = torch.randn(1, 9, 4)
    Feq_int = torch.randn(1, 9, 4)
    unknown = torch.tensor([3, 6, 7])

    out = apply_mesoscopic_dirichlet(
        F,
        Feq,
        F_interior=F_int,
        Feq_interior=Feq_int,
        unknown=unknown,
        enforce="neep_unknown",
    )

    known = [i for i in range(9) if i not in (3, 6, 7)]
    torch.testing.assert_close(out[:, known], F[:, known])
    neep = Feq + (F_int - Feq_int)
    torch.testing.assert_close(out[:, unknown], neep[:, unknown])


def test_characteristic_outflow_rejects_an_unknown_rhs() -> None:
    with pytest.raises(ValueError, match="rhs"):
        CharacteristicOutflow(
            N_spatial_dims=2,
            dimensions=[0],
            boundaries=[1],
            numeric=CPU64,
            rhs="pml",
        )


def test_neep_unknown_face_update_keeps_the_known_populations_and_moves_the_density() -> (
    None
):
    grid = (8, 4)
    solver = face_boundary_solver(
        "characteristic_outflow",
        grid=grid,
        rhs="lodi",
        advance="euler",
        enforce="neep_unknown",
    )
    solver = lbm_solver(solver)
    fields = uniform_lbm_fields(solver, density=1.0, temperature=0.2, velocity=0.05)
    fields.dists["F"] = torch.rand(1, 9, *grid, dtype=torch.float64)
    fields.observables["density"][:, :, -1, :] = 1.1
    known = torch.nonzero(solver.lattice.integer_links[:, 0] >= 0).flatten()
    known_before = fields.dists["F"][:, known, -1, :].clone()

    out = domain_boundary(solver)(solver, fields)

    assert not torch.allclose(
        out.observables["density"][:, :, -1, :],
        torch.full((1, 1, 4), 1.1, dtype=torch.float64),
    )
    torch.testing.assert_close(out.dists["F"][:, known, -1, :], known_before)


def test_viscous_cbc_holds_a_uniform_rest_state_on_the_cases_transport() -> None:
    """With the viscosity the case carries, the viscous CBC face keeps a state at rest
    finite and at its reference density."""
    grid = (16, 12)
    solver = fresh_solver_for(
        "lodi/angular_wave",
        "case.boundary_conditions.x.low.rhs=cbc",
        "case.boundary_conditions.x.high.rhs=cbc",
        f"case.discretization.spatial.grid={list(grid)}".replace(" ", ""),
    )
    fields = uniform_lbm_fields(solver, density=1.0, temperature=0.2)

    out = boundary_of(solver, CharacteristicOutflow)(lbm_solver(solver), fields)

    assert torch.isfinite(out.dists["F"]).all()
    torch.testing.assert_close(
        out.observables["density"],
        torch.ones_like(out.observables["density"]),
        rtol=0,
        atol=1e-6,
    )


_RELAX_GRID = "case.discretization.spatial.grid=[16,12]"


def test_relax_cbc_holds_a_state_at_the_reference_pressure_and_moves_one_off_it() -> (
    None
):
    """With no `p_inf` on the face, the relaxation target is the reference state's
    pressure, so a uniform state at the reference is a fixed point; a state the face is
    told is at another pressure is not."""
    solver = fresh_solver_for("lodi/angular_wave", _RELAX_GRID)
    face = boundary_of(solver, CharacteristicOutflow)
    assert face.rhs == "cbc_relax"
    fields = uniform_lbm_fields(solver, density=1.0, temperature=0.2)

    held = face(lbm_solver(solver), fields.clone())

    assert torch.isfinite(held.dists["F"]).all()
    torch.testing.assert_close(
        held.observables["density"],
        torch.ones_like(held.observables["density"]),
        rtol=0,
        atol=1e-6,
    )

    face.p_inf = 2.0 * 1.0 * 0.2 * 1.0
    moved = face(lbm_solver(solver), fields.clone())
    assert not torch.allclose(
        moved.observables["density"],
        torch.ones_like(moved.observables["density"]),
        rtol=0,
        atol=1e-6,
    )


def test_the_default_far_field_pressure_is_the_reference_pressure_in_solver_units() -> (
    None
):
    """In a physical unit system the default `p_inf` is the reference state's pressure
    converted by the same factor as any pressure the case authors."""
    solver = fresh_solver_for("lodi/angular_wave", variant="SI_scaled")
    case = solver.context.physics_parameters.case
    assert isinstance(case, CompressibleFluidsPhysicsParameters)
    density, temperature = case.reference.density, case.reference.temperature
    assert density is not None and temperature is not None
    physical = float(density * case.R_specific * temperature)
    expected = solver.scalar_to("pressure", torch.tensor(physical, dtype=torch.float64))

    with solver_units(solver):
        p_inf = reference_ideal_gas_pressure(lbm_solver(solver), context="test")

    assert p_inf == pytest.approx(float(expected), rel=1e-12)
    assert p_inf != pytest.approx(physical)


def test_the_default_relax_length_is_the_reference_length_in_cells() -> None:
    """`reference.length` is a case-units number: the default relax length is that over
    the length one lattice unit measures, in whichever units the context is in."""
    solver = fresh_solver_for("lodi/angular_wave", variant="SI_scaled")
    case = solver.context.physics_parameters.case
    assert isinstance(case, CompressibleFluidsPhysicsParameters)
    assert case.reference.length is not None
    authored = float(case.reference.length)
    cell = solver.context.units.conversion.C_x
    assert cell != 1.0

    outside = reference_length_in_cells(lbm_solver(solver), context="test")
    with solver_units(solver):
        inside = reference_length_in_cells(lbm_solver(solver), context="test")

    assert outside == pytest.approx(authored / cell)
    assert inside == pytest.approx(outside)

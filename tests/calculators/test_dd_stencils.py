# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
`neurde/calculators`: the lattice-stencil diagnostics under domain decomposition
(vorticity, and the current and divergence of B).

On a decomposed run each rank evaluates the stencil on its brick plus the halo the real
`exchange_halo` fills. One rank owning the whole periodic box with a halo on x is the
decomposed path with a real exchange and no peer to wait for: the cells it owns must
equal what the single-domain stencil gives, in every cell.
"""

from __future__ import annotations

import torch
from neurde.calculators.macroscopic import MagneticFieldGradients, Vorticity
from neurde.config.components.calculators import (
    MagneticFieldGradientsConfig,
    VorticityConfig,
)
from neurde.fields import Fields
from neurde.simulation.access import kinetic_solver_of
from tests.support.contexts import halo_domain
from tests.support.externals import single_rank_process_group
from tests.support.fields import linear_ramp_field
from tests.support.solvers import fresh_solver_for, solver_for

NX, NY = 8, 6
GRID = f"case.discretization.spatial.grid=[{NX},{NY}]"
HALO_ON_X = (1, 0)


def test_the_decomposed_vorticity_equals_the_single_domain_one_where_a_rank_owns() -> (
    None
):
    single = kinetic_solver_of(solver_for("testing/minimal_weakly", GRID))
    velocity = linear_ramp_field((NX, NY))
    temperature = torch.full(
        (1, 1, NX, NY), single.lattice.reference_temperature, dtype=torch.float64
    )
    fields = Fields.build(
        catalog=None,
        observables={"velocity": velocity, "temperature": temperature},
    )
    calculator = Vorticity(VorticityConfig())
    reference = calculator.compute(fields, single)["vorticity"]

    with single_rank_process_group():
        domain = halo_domain((NX, NY), halo_width=HALO_ON_X, periodic=True)
        decomposed = fresh_solver_for("testing/minimal_weakly", GRID, domain=domain)
        observed = calculator.compute(fields, decomposed)["vorticity"]

    torch.testing.assert_close(observed, reference, rtol=1e-12, atol=1e-12)


def test_the_decomposed_div_b_and_current_equal_the_single_domain_ones() -> None:
    single = kinetic_solver_of(solver_for("testing/minimal_mhd", GRID))
    magnetic_field = linear_ramp_field((NX, NY))
    temperature = torch.full(
        (1, 1, NX, NY), single.lattice.reference_temperature, dtype=torch.float64
    )
    fields = Fields.build(
        catalog=None,
        observables={"magnetic_field": magnetic_field, "temperature": temperature},
    )
    calculator = MagneticFieldGradients(MagneticFieldGradientsConfig())
    reference = calculator.compute(fields, single)

    with single_rank_process_group():
        domain = halo_domain((NX, NY), halo_width=HALO_ON_X, periodic=True)
        decomposed = fresh_solver_for("testing/minimal_mhd", GRID, domain=domain)
        observed = calculator.compute(fields, decomposed)

    torch.testing.assert_close(
        observed["divergence_b"], reference["divergence_b"], rtol=1e-12, atol=1e-12
    )
    torch.testing.assert_close(
        observed["current"], reference["current"], rtol=1e-12, atol=1e-12
    )

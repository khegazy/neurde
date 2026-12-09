# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
`neurde/equilibrium_closures/numeric/levermore.py`: the Levermore target carries the
ideal-gas enthalpy, with the gas constant at R != 1.

Every lattice run has ``R_lat = 1``, where a dropped ``R_specific`` is an IEEE no-op; it
was dropped in the Levermore enthalpy until the units work restored it. The existing
Levermore solver test builds its expected target with the same R-less
``enthalpy = energy + temperature`` the bug had, so it validates the Newton solver
against its own assumption. These pin the TARGET construction at R = 2, where the
mistake is a 17% error rather than nothing: the correct ``H = e + R T`` reproduces the
first moment to 4e-16, the R-less ``H = e + T`` is off by 1.7e-1, and both are
asserted.
"""

from __future__ import annotations

import pytest
import torch
from neurde.config.common.lattice import LatticeConfig
from neurde.config.components.closure import LevermoreClosure
from neurde.context.context import NeurdeContext
from neurde.equilibrium_closures.numeric.levermore import Levermore
from neurde.fields import Fields
from neurde.logging import NeurdeProcessLog
from neurde.physics_schemes.compressible_fluids.physics import CompressibleFluids
from tests.support.configs import learned_closure_config
from tests.support.contexts import grid_context
from tests.support.physics import physics_for

R_SPECIFIC = 2.0
GAMMA = 1.4
CV = R_SPECIFIC / (GAMMA - 1.0)
"""A non-unit gas constant with a consistent heat capacity: an inconsistent pair would
make a failure ambiguous between "the enthalpy is wrong" and "the fixture is not an
ideal gas"."""


def levermore_in(context: NeurdeContext) -> Levermore:
    """The Levermore equilibrium of ``G``, built in *context*."""
    return Levermore(
        population_label="G",
        model_config=learned_closure_config(
            {
                "type": "levermore",
                "initial_guess": "analytic",
                "max_iterations": 80,
                "atol": 1e-13,
            },
            kind=LevermoreClosure,
        ),
        lattice_config=LatticeConfig.model_validate(
            {"type": "D2Q9", "use_static_weights": False}
        ),
        logger=NeurdeProcessLog.null("tests.equilibria"),
        context=context,
    )


@pytest.fixture
def levermore() -> Levermore:
    return levermore_in(
        physics_for(
            CompressibleFluids,
            {
                "prandtl": 0.71,
                "dynamic_viscosity": 0.1,
                "R_specific": R_SPECIFIC,
                "specific_heat_ratio": GAMMA,
            },
            grid=(4, 4),
        ).context
    )


def moving_gas_state() -> Fields:
    """A uniform, gently moving state (small Ma keeps the closures in range)."""
    velocity = torch.zeros(1, 2, 2, 2, dtype=torch.float64)
    velocity[:, 0] = 0.05
    velocity[:, 1] = -0.03
    return Fields.build(
        catalog=None,
        observables={
            "density": torch.full((1, 1, 2, 2), 1.2, dtype=torch.float64),
            "velocity": velocity,
            "temperature": torch.full((1, 1, 2, 2), 0.25, dtype=torch.float64),
        },
    )


def test_levermore_geq_reproduces_the_energy_and_enthalpy_moments(
    levermore: Levermore,
) -> None:
    """
    The solved Geq matches ``sum_i Geq = 2 rho E`` and ``sum_i Geq c_i = 2 rho H u``
    with the ideal-gas specific enthalpy ``H = e + R T`` [@Saadat2019, Eqs. 11-12].

    This is the moment target the Newton solve is given, so it is the seam where a
    dropped gas constant lands.
    """
    fields = moving_gas_state()
    density = fields.observables["density"]
    velocity = fields.observables["velocity"]
    temperature = fields.observables["temperature"]

    levermore.equilibrium(fields)

    geq = fields.dists["Geq"]
    velocities = levermore.lattice.velocities.to(torch.float64)
    zeroth = geq.sum(1, keepdim=True)
    first = torch.tensordot(geq, velocities, dims=([1], [0])).movedim(-1, 1)
    energy = temperature * CV + 0.5 * (velocity**2).sum(1, keepdim=True)
    enthalpy = energy + R_SPECIFIC * temperature
    torch.testing.assert_close(zeroth, 2.0 * density * energy, rtol=1e-12, atol=0.0)
    torch.testing.assert_close(
        first, 2.0 * density * enthalpy * velocity, rtol=1e-12, atol=0.0
    )
    # The historical mistake, quantified: h = e + T (no R) misses by ~17% here.
    assert not torch.allclose(
        first, 2.0 * density * (energy + temperature) * velocity, rtol=1e-3, atol=0.0
    )


def test_levermore_requires_the_gas_constant() -> None:
    """
    A physics that is not the compressible gas RAISES instead of silently assuming 1.

    The enthalpy cannot be formed without ``R_specific`` (nor the energy without
    ``Cv``), and a default of 1 would be correct only for the lattice-anchored case:
    exactly the silent-default class the units work removed.
    """
    isothermal = levermore_in(grid_context((4, 4)))  # a physics with no gas constant

    with pytest.raises(TypeError, match="the Levermore equilibrium needs"):
        isothermal.equilibrium(moving_gas_state())


def uniform_state(density: float, temperature: float) -> Fields:
    """The moving gas of `moving_gas_state`, at *density* and *temperature*."""
    fields = moving_gas_state()
    fields.observables["density"] = torch.full_like(
        fields.observables["density"], density
    )
    fields.observables["temperature"] = torch.full_like(
        fields.observables["temperature"], temperature
    )
    return fields


@pytest.mark.parametrize("density", [1e-9, 1e-12])
def test_levermore_keeps_a_dilute_density_where_a_fixed_clamp_inflated_it(
    levermore: Levermore, density: float
) -> None:
    """
    A density below 1e-6 is a legitimate state in solver units.

    The positivity guard is the dtype's floor, so the zeroth moment is the one asked
    for; it used to be 1e-6, which put 1e3 to 1e6 times too much mass in the population.
    """
    fields = uniform_state(density, 0.25)
    velocity = fields.observables["velocity"]
    energy = 0.25 * CV + 0.5 * (velocity**2).sum(1, keepdim=True)

    levermore.equilibrium(fields)

    torch.testing.assert_close(
        fields.dists["Geq"].sum(1, keepdim=True),
        2.0 * density * energy,
        rtol=1e-12,
        atol=0.0,
    )


def test_levermore_fails_loudly_in_a_cell_it_cannot_solve_rather_than_clamp_it(
    levermore: Levermore,
) -> None:
    """
    Below its Newton range (here T = 1e-9) the closure has no solution.

    The cell comes out non-finite, which stops the rollout, instead of a clamped
    temperature of 1e-6 that returned finite populations carrying the wrong energy by a
    factor of ~300.
    """
    fields = uniform_state(1.0, 1e-9)

    levermore.equilibrium(fields)

    assert not torch.isfinite(fields.dists["Geq"]).all()

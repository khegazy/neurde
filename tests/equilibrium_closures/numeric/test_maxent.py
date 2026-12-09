# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
`neurde/equilibrium_closures/numeric/maxent.py`: the two Levermore closures solve per
unit density and scale by it.

With the density in the target the solve's absolute tolerance meant ``atol / rho`` of it:
at ``rho = 1e8`` and ``atol = 1e-12`` a relative 1e-20, below roundoff, so a good part of
the cells of a state spanning twelve decades of density never converged. Per unit density the
multipliers do not depend on ``rho`` at all.
"""

from __future__ import annotations

import pytest
import torch
from neurde.config.common.lattice import LatticeConfig
from neurde.config.components.closure import (
    LevermoreClosure,
    LevermoreIsothermalClosure,
)
from neurde.equilibrium_closures.numeric.levermore import Levermore
from neurde.equilibrium_closures.numeric.levermore_isothermal import (
    LevermoreIsothermal,
)
from neurde.equilibrium_closures.numeric.maxent_solve import build_maxent_basis
from neurde.fields import Fields
from neurde.logging import NeurdeProcessLog
from neurde.physics_schemes.compressible_fluids.physics import CompressibleFluids
from neurde.utils.newton.warm_start import BULK
from tests.support.configs import learned_closure_config
from tests.support.physics import physics_for

GAMMA = 1.4
CELLS = 16


def closure(kind: str, **config: object) -> Levermore | LevermoreIsothermal:
    isothermal = kind == "levermore_isothermal"
    model_config = learned_closure_config({"type": kind, **config})
    lattice_config = LatticeConfig.model_validate(
        {"type": "D2Q9", "use_static_weights": isothermal}
    )
    logger = NeurdeProcessLog.null("tests.maxent")
    context = physics_for(
        CompressibleFluids,
        {
            "prandtl": 0.71,
            "dynamic_viscosity": 0.1,
            "R_specific": 1.0,
            "specific_heat_ratio": GAMMA,
        },
        grid=(4, 4),
    ).context
    if isothermal:
        assert isinstance(model_config, LevermoreIsothermalClosure)
        return LevermoreIsothermal(
            population_label="F",
            model_config=model_config,
            lattice_config=lattice_config,
            logger=logger,
            context=context,
        )
    assert isinstance(model_config, LevermoreClosure)
    return Levermore(
        population_label="G",
        model_config=model_config,
        lattice_config=lattice_config,
        logger=logger,
        context=context,
    )


def state(density: torch.Tensor) -> Fields:
    """One cell of each *density*, on a 4 x 4 grid, at a fixed velocity and
    temperature."""
    velocity = torch.zeros(1, 2, 4, 4, dtype=torch.float64)
    velocity[:, 0] = 0.07
    velocity[:, 1] = -0.04
    return Fields.build(
        catalog=None,
        observables={
            "density": density.reshape(1, 1, 4, 4),
            "velocity": velocity,
            "temperature": torch.full((1, 1, 4, 4), 0.3, dtype=torch.float64),
        },
    )


@pytest.mark.parametrize("kind", ["levermore", "levermore_isothermal"])
@pytest.mark.parametrize("guess", ["zero", "analytic"])
def test_every_cell_converges_over_twelve_decades_of_density(
    kind: str, guess: str
) -> None:
    equilibrium = closure(kind, initial_guess=guess)
    density = torch.logspace(-4, 8, CELLS, dtype=torch.float64)

    equilibrium.equilibrium(state(density))

    carry = equilibrium.resolve_warm_start(BULK)
    assert carry.lambdas_converged_mask is not None
    assert carry.lambdas_converged_mask.all()


@pytest.mark.parametrize("kind", ["levermore", "levermore_isothermal"])
def test_the_multipliers_of_a_state_do_not_depend_on_its_density(kind: str) -> None:
    """Scaling the density scales the distribution and leaves the multipliers: so a
    warm start that carries them is not made stale by a change of density."""
    low, high = closure(kind), closure(kind)
    ones = torch.ones(CELLS, dtype=torch.float64)

    low.equilibrium(state(ones))
    high.equilibrium(state(37.0 * ones))

    lambdas_low = low.resolve_warm_start(BULK).lambdas
    lambdas_high = high.resolve_warm_start(BULK).lambdas
    assert lambdas_low is not None and lambdas_high is not None
    torch.testing.assert_close(lambdas_low, lambdas_high, rtol=0.0, atol=1e-10)


def state_on(shape: tuple[int, ...], batch: int = 1) -> Fields:
    """Cells of density one on a grid of any *shape*, at a fixed velocity."""
    velocity = torch.zeros(batch, 2, *shape, dtype=torch.float64)
    velocity[:, 0] = 0.07
    velocity[:, 1] = -0.04
    return Fields.build(
        catalog=None,
        observables={
            "density": torch.ones(batch, 1, *shape, dtype=torch.float64),
            "velocity": velocity,
            "temperature": torch.full((batch, 1, *shape), 0.3, dtype=torch.float64),
        },
    )


@pytest.mark.parametrize("kind", ["levermore", "levermore_isothermal"])
@pytest.mark.parametrize("second", [((7, 1), 1), ((5, 7), 1), ((4, 4), 2)])
def test_a_call_on_another_grid_starts_cold_instead_of_reading_the_last_warm_start(
    kind: str, second: tuple[tuple[int, ...], int]
) -> None:
    """The warm start belongs to the grid it was made on: another cell count, grid
    shape or batch size is a cold solve, equal to that of a fresh closure."""
    shape, batch = second
    reused, fresh = closure(kind), closure(kind)
    reused.equilibrium(state_on((5, 7)) if shape != (5, 7) else state_on((35, 1)))

    got, expected = state_on(shape, batch), state_on(shape, batch)
    reused.equilibrium(got)
    fresh.equilibrium(expected)

    torch.testing.assert_close(
        got.dists[reused.equilibrium_key], expected.dists[fresh.equilibrium_key]
    )
    carry = reused.resolve_warm_start(BULK)
    assert carry.fits(batch, shape)


def test_the_isothermal_distribution_reproduces_mass_and_momentum() -> None:
    equilibrium = closure("levermore_isothermal")
    density = torch.logspace(-2, 2, CELLS, dtype=torch.float64)
    fields = state(density)

    equilibrium.equilibrium(fields)

    feq = fields.dists[equilibrium.equilibrium_key]
    links = build_maxent_basis(equilibrium.lattice, equilibrium.numeric)[:, 1:]
    mass = feq.sum(dim=1)
    momentum = torch.einsum("bqxy,qd->bdxy", feq, links)
    torch.testing.assert_close(mass, density.reshape(1, 4, 4), rtol=1e-12, atol=0.0)
    torch.testing.assert_close(
        momentum,
        fields.observables["velocity"] * density.reshape(1, 1, 4, 4),
        rtol=1e-10,
        atol=1e-14,
    )

# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""Renormalisation of the learned equilibrium's raw output
(`neurde.equilibrium_closures.learned.equilibrium`)."""

from __future__ import annotations

import pytest
import torch
from neurde.equilibrium_closures.learned.renormalization import (
    ConservativeProjection,
    DensityExponential,
    DensityWeightedExponential,
    EnergySoftmax,
    EnergySoftmaxFluxCorrection,
    SoftmaxMass,
)
from neurde.fields import Fields
from tests.support.contexts import CPU64
from tests.support.physics import lattice
from tests.support.solvers import learned_closure_for

SMALL_MLP = (
    "~model.equilibrium_closure.G.method.coeff_layers",
    "+model.equilibrium_closure.G.method.coeff_layers=[-1,8,8]",
    "~model.equilibrium_closure.G.method.basis_layers",
    "+model.equilibrium_closure.G.method.basis_layers=[2,8,8]",
)


def test_exponential_renormalization_zero_inits_the_last_coefficient_layer() -> None:
    """``exponential`` zero-initialises the coefficient head, or ``exp(raw)`` blows up
    on large grids."""
    torch.manual_seed(0)
    height, width, batch = 32, 24, 4
    observables = {
        "density": torch.rand(batch, 1, height, width, dtype=torch.float64) + 0.5,
        "velocity": torch.randn(batch, 2, height, width, dtype=torch.float64) * 0.1,
        "temperature": torch.rand(batch, 1, height, width, dtype=torch.float64) * 0.2
        + 0.1,
    }
    model = learned_closure_for(
        "testing/minimal_compressible", *SMALL_MLP, population="G"
    )
    fields = Fields.build(
        catalog=None,
        dists={},
        mesoscopic={},
        observables=observables,
        units="lattice",
        normalization_type="none",
    )

    with torch.no_grad():
        model(fields)

    geq = fields.dists["Geq"]
    assert float(geq.max()) < 10.0
    assert float(geq.mean()) < 5.0


@pytest.mark.parametrize("mass", ["density", "height"])
def test_a_mass_renormalization_sums_to_the_physics_own_mass_observable(
    mass: str,
) -> None:
    """The population the learned equilibrium returns sums to the observable its physics
    names as mass (a shallow layer's ``height``, a gas's ``density``), whatever the
    network said."""
    torch.manual_seed(0)
    grid = (6, 5)
    variables = {
        mass: torch.rand(2, 1, *grid, dtype=torch.float64) + 0.5,
        "velocity": torch.zeros(2, 2, *grid, dtype=torch.float64),
        "temperature": torch.full((2, 1, *grid), 1 / 3, dtype=torch.float64),
    }
    renormalization = SoftmaxMass(
        lattice=lattice("D2Q9"),
        physics_parameters={},
        numeric=CPU64,
        label="F",
        mass_observable=mass,
    )

    equilibrium, _ = renormalization(
        torch.randn(2, 9, *grid, dtype=torch.float64), variables
    )

    torch.testing.assert_close(equilibrium.sum(dim=1, keepdim=True), variables[mass])


def test_the_conservative_projection_has_the_mass_and_the_momentum_it_is_asked_for() -> (
    None
):
    """Whatever positive candidate the network proposes, the projection onto the
    conserved moments leaves a population whose zeroth moment is the density and whose
    first is the momentum."""
    torch.manual_seed(1)
    grid = (6, 5)
    d2q9 = lattice("D2Q9")
    density = torch.rand(2, 1, *grid, dtype=torch.float64) + 0.5
    velocity = 0.05 * torch.randn(2, 2, *grid, dtype=torch.float64)
    variables = {
        "density": density,
        "velocity": velocity,
        "temperature": torch.full((2, 1, *grid), 1 / 3, dtype=torch.float64),
    }
    renormalization = ConservativeProjection(
        lattice=d2q9,
        physics_parameters={},
        numeric=CPU64,
        label="F",
        mass_observable="density",
    )

    equilibrium, extra = renormalization(
        0.1 * torch.randn(2, 9, *grid, dtype=torch.float64), variables
    )

    assert extra == {}
    torch.testing.assert_close(equilibrium.sum(dim=1, keepdim=True), density)
    momentum = torch.einsum("bq...,qd->bd...", equilibrium, d2q9.velocities.double())
    torch.testing.assert_close(momentum, density * velocity)


def _gas_variables(
    grid: tuple[int, ...], gamma: float | None = None
) -> dict[str, torch.Tensor]:
    variables = {
        "density": torch.rand(2, 1, *grid, dtype=torch.float64) + 0.5,
        "velocity": torch.randn(2, 2, *grid, dtype=torch.float64) * 0.2,
        "temperature": torch.rand(2, 1, *grid, dtype=torch.float64) * 0.3 + 0.1,
    }
    if gamma is not None:
        variables["specific_heat_ratio"] = torch.full(
            (2, 1, *grid), gamma, dtype=torch.float64
        )
    return variables


def _renormalization(cls: type, **parameters: float):
    return cls(
        lattice=lattice("D2Q9"),
        physics_parameters=parameters,
        numeric=CPU64,
        label="G",
        mass_observable="density",
    )


def test_the_density_renormalizations_are_homogeneous_in_the_density() -> None:
    """Doubling the density doubles the populations, for the same raw output."""
    torch.manual_seed(0)
    grid = (4, 3)
    raw = torch.randn(2, 9, *grid, dtype=torch.float64)
    variables = _gas_variables(grid)
    doubled = {**variables, "density": 2.0 * variables["density"]}

    for cls in (DensityExponential, DensityWeightedExponential):
        renormalization = _renormalization(cls)
        once, _ = renormalization(raw, variables)
        twice, _ = renormalization(raw, doubled)
        torch.testing.assert_close(twice, 2.0 * once)
    plain, _ = _renormalization(DensityExponential)(raw, variables)
    torch.testing.assert_close(plain, variables["density"] * torch.exp(raw))


@pytest.mark.parametrize("gamma", [None, 1.4, 2.0])
def test_the_energy_softmax_sums_to_twice_the_energy_density(
    gamma: float | None,
) -> None:
    """The populations sum to ``2 rho E`` whatever the network said, with ``C_v`` from
    the physics or from the ``specific_heat_ratio`` of the variables."""
    torch.manual_seed(0)
    grid = (4, 3)
    variables = _gas_variables(grid, gamma)
    renormalization = _renormalization(EnergySoftmax, Cv=2.5, R_specific=1.0)
    heat_capacity = 2.5 if gamma is None else 1.0 / (gamma - 1.0)

    populations, _ = renormalization(
        torch.randn(2, 9, *grid, dtype=torch.float64), variables
    )

    energy = heat_capacity * variables["temperature"] + 0.5 * variables[
        "velocity"
    ].square().sum(dim=1, keepdim=True)
    torch.testing.assert_close(
        populations.sum(dim=1, keepdim=True), 2.0 * variables["density"] * energy
    )
    assert float(populations.min()) > 0.0


def test_the_energy_softmax_is_finite_where_the_weights_of_the_lattice_are_not_positive() -> (
    None
):
    """
    The weights of a shifted lattice leave the positive numbers at a high temperature.

    The softmax holds them above the floor, so the populations stay finite.
    """
    shifted = lattice("D2Q9", shifts=[0.55, 0.0], use_static_weights=False)
    grid = (3, 3)
    variables = _gas_variables(grid)
    variables["temperature"] = torch.full((2, 1, *grid), 1.3, dtype=torch.float64)
    renormalization = EnergySoftmax(
        lattice=shifted,
        physics_parameters={"Cv": 2.5},
        numeric=CPU64,
        label="G",
        mass_observable="density",
    )

    populations, _ = renormalization(
        torch.zeros(2, 9, *grid, dtype=torch.float64), variables
    )

    assert torch.isfinite(populations).all()


@pytest.mark.parametrize("gamma", [None, 1.4])
def test_the_flux_correction_gives_the_sum_and_the_flux_of_the_gas(
    gamma: float | None,
) -> None:
    """Whatever the network said, on a shifted lattice, the populations sum to
    ``2 rho E`` and their first moment is ``2 (rho E + p) u`` with ``p = rho R T``."""
    torch.manual_seed(0)
    grid = (4, 3)
    shifted = lattice("D2Q9", shifts=[0.55, 0.0], use_static_weights=False)
    variables = _gas_variables(grid, gamma)
    renormalization = EnergySoftmaxFluxCorrection(
        lattice=shifted,
        physics_parameters={"Cv": 2.5, "R_specific": 1.0},
        numeric=CPU64,
        label="G",
        mass_observable="density",
    )

    populations, extra = renormalization(
        torch.randn(2, 9, *grid, dtype=torch.float64), variables
    )

    heat_capacity = 2.5 if gamma is None else 1.0 / (gamma - 1.0)
    density, velocity = variables["density"], variables["velocity"]
    temperature = variables["temperature"]
    energy = heat_capacity * temperature + 0.5 * velocity.square().sum(
        dim=1, keepdim=True
    )
    assert extra == {}
    torch.testing.assert_close(
        populations.sum(dim=1, keepdim=True), 2.0 * density * energy
    )
    flux = torch.einsum("bq...,qd->bd...", populations, shifted.velocities.double())
    torch.testing.assert_close(
        flux, 2.0 * (density * energy + density * temperature) * velocity
    )


def test_the_flux_correction_moves_the_softmax_only_along_the_conserved_moments() -> (
    None
):
    """The correction lies in the span of the rows ``1`` and ``c`` of the lattice, so the
    network alone decides the part of the populations outside that span."""
    torch.manual_seed(2)
    grid = (4, 3)
    variables = _gas_variables(grid)
    raw = torch.randn(2, 9, *grid, dtype=torch.float64)
    corrected = _renormalization(EnergySoftmaxFluxCorrection, Cv=2.5)
    plain = _renormalization(EnergySoftmax, Cv=2.5)

    difference = corrected(raw, variables)[0] - plain(raw, variables)[0]

    d2q9 = lattice("D2Q9")
    moment_map = torch.cat(
        [torch.ones(1, 9, dtype=torch.float64), d2q9.velocities.double().T]
    )
    moments = torch.einsum("mq,bq...->bm...", moment_map, difference)
    rebuilt = torch.einsum("qm,bm...->bq...", torch.linalg.pinv(moment_map), moments)
    torch.testing.assert_close(rebuilt, difference)

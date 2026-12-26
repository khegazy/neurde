# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""Renormalisation of the learned equilibrium's raw output
(`neurde.equilibrium_closures.learned.equilibrium`)."""

from __future__ import annotations

import pytest
import torch
from neurde.equilibrium_closures.learned.equilibrium import LearnedEquilibrium
from neurde.equilibrium_closures.learned.renormalization import (
    Exponential,
    Identity,
    Softmax,
)
from neurde.fields import Fields
from neurde.simulation.statistics import RenormalizationStats
from tests.support.assertions import narrow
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
        data_normalization="none",
    )

    with torch.no_grad():
        model(fields)

    geq = fields.dists["Geq"]
    assert float(geq.max()) < 10.0
    assert float(geq.mean()) < 5.0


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


def _corrected_model(case: str, label: str, orders: str, *overrides: str):
    model = learned_closure_for(
        case,
        f"model.equilibrium_closure.{label}.renormalization.form=softmax",
        f"model.equilibrium_closure.{label}.renormalization.correct={orders}",
        *overrides,
        population=label,
    )
    return narrow(model, LearnedEquilibrium)


@pytest.mark.parametrize("gamma", [None, 1.4, 2.0])
@pytest.mark.parametrize("label", ["F", "G"])
def test_a_built_closure_has_the_sum_and_the_flux_of_its_population(
    label: str, gamma: float | None
) -> None:
    """Whatever the network says, ``F`` has ``rho`` and ``rho u``, and ``G`` has
    ``2 rho E`` and ``2 (rho E + p) u``, with ``C_v`` from the physics or from the
    ``specific_heat_ratio`` of a sample."""
    torch.manual_seed(0)
    chosen = () if label == "G" else ("model=learned_closure_mlp_f",)
    model = _corrected_model("testing/minimal_compressible", label, "[1]", *chosen)
    renormalization = model.renormalization
    variables = _gas_variables((4, 3), gamma)

    populations = renormalization(
        torch.randn(2, 9, 4, 3, dtype=torch.float64), variables
    )

    parameters = model.context.physics_parameters
    density, velocity = variables["density"], variables["velocity"]
    temperature = variables["temperature"]
    if label == "F":
        sum_, flux = density, density * velocity
    else:
        cv = parameters.Cv if gamma is None else 1.0 / (gamma - 1.0)
        energy = cv * temperature + 0.5 * velocity.square().sum(1, keepdim=True)
        sum_ = 2.0 * density * energy
        flux = (sum_ + 2.0 * density * temperature) * velocity
    torch.testing.assert_close(populations.sum(dim=1, keepdim=True), sum_)
    torch.testing.assert_close(
        torch.einsum("bq...,qd->bd...", populations, model.lattice.velocities), flux
    )


@pytest.mark.parametrize(
    ("case", "moment"),
    [
        ("testing/minimal_compressible", "density_moment"),
        ("testing/minimal_weakly", "density_moment"),
        ("testing/minimal_swe", "height_moment"),
    ],
)
def test_the_softmax_of_the_mass_population_sums_to_the_physics_own_mass(
    case: str, moment: str
) -> None:
    mass = "height" if moment == "height_moment" else "density"
    chosen = ("model=learned_closure_mlp_f",) if case.endswith("compressible") else ()
    model = narrow(
        learned_closure_for(
            case,
            "model.equilibrium_closure.F.renormalization.form=softmax",
            *chosen,
            population="F",
        ),
        LearnedEquilibrium,
    )
    variables = {
        mass: torch.rand(2, 1, 4, 3, dtype=torch.float64) + 0.5,
        "temperature": torch.full((2, 1, 4, 3), 1 / 3, dtype=torch.float64),
    }

    populations = model.renormalization(
        torch.randn(2, 9, 4, 3, dtype=torch.float64), variables
    )

    assert model.renormalization.moment_method.__name__ == moment
    torch.testing.assert_close(populations.sum(dim=1, keepdim=True), variables[mass])


def _renormalization(cls: type, correct: tuple[int, ...] = (), **kwargs: object):
    def moment(variables, order):
        rho = variables["density"]
        return rho if order == 0 else rho * variables["velocity"]

    arguments = {"moment": moment, **kwargs}
    return cls(
        lattice=arguments.pop("lattice", lattice("D2Q9")),
        physics_parameters={},
        numeric=CPU64,
        label="F",
        correct=correct,
        **arguments,
    )


@pytest.mark.parametrize("cls", [Identity, Exponential, Softmax])
def test_the_correction_gives_the_corrected_moments_to_every_form(cls: type) -> None:
    torch.manual_seed(1)
    variables = _gas_variables((4, 3))

    populations = _renormalization(cls, (0, 1))(
        0.1 * torch.randn(2, 9, 4, 3, dtype=torch.float64), variables
    )

    torch.testing.assert_close(
        populations.sum(dim=1, keepdim=True), variables["density"]
    )
    torch.testing.assert_close(
        torch.einsum(
            "bq...,qd->bd...", populations, lattice("D2Q9").velocities.double()
        ),
        variables["density"] * variables["velocity"],
    )


def test_the_correction_moves_the_form_only_along_the_corrected_moments() -> None:
    """The change lies in the span of the rows ``1`` and ``c`` of the lattice, so the
    network alone decides the part of the populations outside that span."""
    torch.manual_seed(2)
    variables = _gas_variables((4, 3))
    raw = torch.randn(2, 9, 4, 3, dtype=torch.float64)

    difference = _renormalization(Softmax, (1,))(raw, variables) - _renormalization(
        Softmax
    )(raw, variables)

    velocities = lattice("D2Q9").velocities.double()
    assert difference.abs().max() > 0
    rows = velocities.T
    moments = torch.einsum("mq,bq...->bm...", rows, difference)
    rebuilt = torch.einsum("qm,bm...->bq...", torch.linalg.pinv(rows), moments)
    torch.testing.assert_close(rebuilt, difference)


def test_the_softmax_is_finite_where_the_weights_of_the_lattice_are_not_positive() -> (
    None
):
    """
    The weights of a shifted lattice leave the positive numbers at a high
    temperature.

    The softmax holds them above the floor.
    """
    shifted = lattice("D2Q9", shifts=[0.55, 0.0], use_static_weights=False)
    variables = _gas_variables((3, 3))
    variables["temperature"] = torch.full((2, 1, 3, 3), 1.3, dtype=torch.float64)

    populations = _renormalization(Softmax, lattice=shifted)(
        torch.zeros(2, 9, 3, 3, dtype=torch.float64), variables
    )

    assert torch.isfinite(populations).all()


def test_orders_that_the_lattice_cannot_give_independently_are_refused() -> None:
    """On D2Q9 ``c_x^3 = c_x``, so a pseudo-inverse would return a fit."""
    with pytest.raises(ValueError, match="independently"):
        _renormalization(Softmax, (0, 1, 2, 3))


@pytest.mark.parametrize(("cls", "correct"), [(Softmax, ()), (Exponential, (1,))])
def test_a_population_with_no_moment_method_is_refused(
    cls: type, correct: tuple[int, ...]
) -> None:
    with pytest.raises(ValueError, match="no moment method"):
        _renormalization(cls, correct, moment=None)


def test_a_corrected_closure_reports_its_negative_values() -> None:
    model = _corrected_model("testing/minimal_compressible", "G", "[1]")
    geq = torch.ones(1, 9, 2, 2, dtype=torch.float64)
    geq[0, 0, 0, 0] = -0.25
    fields = Fields.build(
        catalog=None,
        dists={"Geq": geq},
        mesoscopic={},
        observables={},
        units="lattice",
        data_normalization="none",
    )

    sample = model.step_diagnostics(fields)

    assert sample is not None
    assert sample.kind is RenormalizationStats
    torch.testing.assert_close(
        sample.values, torch.tensor([1 / 36, 0.25], dtype=torch.float64)
    )

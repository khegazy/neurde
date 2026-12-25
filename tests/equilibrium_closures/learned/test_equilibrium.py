# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""The learned equilibrium (`neurde.equilibrium_closures.learned.equilibrium`) as `get_model` builds
it from a composed case: the exponential closure over the MLP method and the physics'
own ``gamma`` as a feature."""

from __future__ import annotations

import pytest
import torch
from neurde.equilibrium_closures.learned.equilibrium import LearnedEquilibrium
from neurde.equilibrium_closures.learned.mlp import MLPMethod
from neurde.fields import Fields
from neurde.utils.cell_set import CellSet
from tests.support.ibm import varied_lattice_fields
from tests.support.obstacles import cylinder
from tests.support.solvers import learned_equilibrium_for

COMPRESSIBLE = "testing/minimal_compressible"
SMALL_MLP = (
    "~model.equilibrium_closure.G.method.coeff_layers",
    "+model.equilibrium_closure.G.method.coeff_layers=[-1,8,8]",
    "~model.equilibrium_closure.G.method.basis_layers",
    "+model.equilibrium_closure.G.method.basis_layers=[2,8,8]",
)
WITH_GAMMA = (
    "~model.equilibrium_closure.G.input_observables",
    "+model.equilibrium_closure.G.input_observables="
    "[density,velocity,temperature,specific_heat_ratio]",
)


def lattice_state() -> dict[str, torch.Tensor]:
    """A 2 x 2 flow state in lattice units: density, velocity and temperature."""
    density = torch.tensor([[[[1.0, 1.05], [0.98, 1.02]]]], dtype=torch.float64)
    velocity = torch.tensor(
        [[[[0.00, 0.04], [-0.02, 0.01]], [[0.03, -0.01], [0.02, -0.03]]]],
        dtype=torch.float64,
    )
    return {
        "density": density,
        "velocity": velocity,
        "temperature": torch.full_like(density, 1.0 / 3.0),
    }


def carrier(observables: dict[str, torch.Tensor]) -> Fields:
    return Fields.build(
        catalog=None,
        dists={},
        mesoscopic={},
        observables=observables,
        units="lattice",
        normalization_type="none",
    )


def test_exponential_closure_is_exp_of_the_mlp_output() -> None:
    model = learned_equilibrium_for(COMPRESSIBLE, *SMALL_MLP, population="G")
    observables = lattice_state()
    fields = carrier(observables)

    model(fields)

    features = torch.concatenate(
        [observables[name] for name in model.input_spec.input_observables], dim=1
    )
    raw = model.method(features, model.lattice.velocities, model.context.grid.D)
    torch.testing.assert_close(fields.dists["Geq"], torch.exp(raw))
    assert isinstance(model.method, MLPMethod)


def _coefficient_inputs(model, fields: Fields) -> torch.Tensor:  # noqa: ANN001
    """What the coefficient network was handed on one forward pass of *fields*."""
    captured: list[torch.Tensor] = []
    handle = model.method.coeff.register_forward_pre_hook(
        lambda _module, args: captured.append(args[0].detach().clone())
    )
    try:
        model(fields)
    finally:
        handle.remove()
    return captured[-1]


def test_gamma_feature_falls_back_to_the_physics_own_gamma() -> None:
    """The closure is built with the physics' parameters, so a run that carries no
    ``specific_heat_ratio`` field still feeds the network the case's ``gamma``."""
    model = learned_equilibrium_for(
        COMPRESSIBLE, *SMALL_MLP, *WITH_GAMMA, population="G"
    )

    inputs = _coefficient_inputs(model, carrier(lattice_state()))

    # Features are in the order listed: density, velocity(2), temperature, gamma.
    torch.testing.assert_close(inputs[:, 4], torch.full_like(inputs[:, 4], 1.4))


def test_gamma_feature_prefers_a_sampled_field_over_the_physics_gamma() -> None:
    model = learned_equilibrium_for(
        COMPRESSIBLE, *SMALL_MLP, *WITH_GAMMA, population="G"
    )
    observables = lattice_state()
    observables["specific_heat_ratio"] = torch.full_like(observables["density"], 1.55)

    inputs = _coefficient_inputs(model, carrier(observables))

    torch.testing.assert_close(inputs[:, 4], torch.full_like(inputs[:, 4], 1.55))


@pytest.mark.parametrize(
    ("case", "dist", "channels"),
    [
        # density, a velocity and a magnetic field of one component per axis.
        pytest.param("testing/minimal_mhd", "F", 5, id="mhd-F"),
        pytest.param("testing/minimal_mhd", "Gmag", 4, id="mhd-Gmag"),
    ],
)
def test_a_vector_observable_counts_a_channel_per_axis(
    case: str, dist: str, channels: int
) -> None:
    """The width a learned closure builds its first layer for is the width of the
    features it is given: ``magnetic_field`` is a vector like ``velocity``."""
    model = learned_equilibrium_for(case, population=dist, grid=(4, 4))

    assert isinstance(model, LearnedEquilibrium)
    assert model.input_feature_channels() == channels


def test_the_dimensionless_input_transform_reads_log_density_speed_over_sound_and_log_temperature() -> (
    None
):
    """The network gets ``(log rho, u / sqrt(T), log T)`` and the channels after them as
    they are, and a feature set too narrow for them is refused."""
    from neurde.equilibrium_closures.learned.mlp import compressible_dimensionless

    features = torch.tensor(
        [[[2.0], [0.3], [-0.4], [0.25], [1.4]]], dtype=torch.float64
    )

    out = compressible_dimensionless(features, 2)

    expected = torch.tensor(
        [
            [
                [torch.tensor(2.0).log()],
                [0.3 / 0.5],
                [-0.4 / 0.5],
                [torch.tensor(0.25).log()],
                [1.4],
            ]
        ],
        dtype=torch.float64,
    )
    torch.testing.assert_close(out, expected)
    with pytest.raises(ValueError, match="needs 4 channels"):
        compressible_dimensionless(features[:, :3], 2)


def test_a_learned_equilibrium_of_pointwise_features_is_solved_on_its_cells_alone() -> (
    None
):
    """
    A fixed region reads the equilibrium of a few solid cells.

    The network of a cell does not see the others, so the cells give what the grid gives
    at the same cells.
    """
    grid = (16, 16)
    model = learned_equilibrium_for(COMPRESSIBLE, *SMALL_MLP, population="G", grid=grid)
    cells = CellSet.from_mask(cylinder([8, 8], 3, grid=grid).mask)
    assert model.cell_local

    for seed in (0, 1):
        fields = varied_lattice_fields(grid, seed=seed)
        alone = model.at_cells(fields.observables, cells, like=fields, context="test")
        model.cell_local = False
        on_grid = model.at_cells(fields.observables, cells, like=fields, context="test")
        model.cell_local = True

        torch.testing.assert_close(alone, on_grid, rtol=1e-12, atol=1e-14)


def test_a_learned_equilibrium_is_never_remembered_between_calls() -> None:
    """The weights change, so the equilibrium of a cell that nothing else fixes is not
    kept: ``fixed_by`` stays false whatever the caller holds."""
    model = learned_equilibrium_for(COMPRESSIBLE, *SMALL_MLP, population="G")

    assert model.cell_local
    assert not model.fixed_by(["density", "velocity", "temperature"])


def test_a_learned_equilibrium_that_differentiates_its_features_is_not_cell_local() -> (
    None
):
    """A vorticity feature is a difference over the neighbours of the cell."""
    model = learned_equilibrium_for(
        COMPRESSIBLE,
        *SMALL_MLP,
        "~model.equilibrium_closure.G.input_observables",
        "+model.equilibrium_closure.G.input_observables="
        "[density,velocity,temperature,vorticity]",
        population="G",
    )

    assert not model.input_spec.pointwise
    assert not model.cell_local

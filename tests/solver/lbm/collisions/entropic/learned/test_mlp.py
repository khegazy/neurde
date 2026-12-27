# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The learned entropic MLP (`neurde.solver.lbm.collisions.entropic.learned.mlp`) as `get_model`
builds it from a composed case: how a physics parameter (a Reynolds or Prandtl number)
becomes an input channel, and which a sampled field overrides.
"""

from __future__ import annotations

import pytest
import torch
from neurde.config.collisions.entropic.learned.mlp import EntropicMLPCollision
from neurde.config.common.lattice import LatticeConfig
from neurde.constants import ELBM_BGK_ALPHA
from neurde.data.fields_from_model import fields_from_model
from neurde.fields import Fields
from neurde.logging import NeurdeProcessLog
from neurde.solver.lbm.collisions.entropic.learned.mlp import MLP
from neurde.solver.lbm.collisions.filters.threshold import Threshold
from tests.support.assertions import present
from tests.support.configs import collision_config
from tests.support.contexts import grid_context
from tests.support.externals import ddp_wrapped, single_rank_process_group
from tests.support.fields import (
    flow_observables,
    lattice_carrier,
    nonequilibrium_carrier,
    predicted_scale,
)
from tests.support.physics import lattice
from tests.support.solvers import learned_entropic_overrides, standalone_collision_for

COMPRESSIBLE = "testing/minimal_compressible"
SWE = "testing/minimal_swe"


def mlp_over(*observables: str) -> tuple[str, ...]:
    """Overrides that make the model's collision a small entropic MLP on *observables*."""
    return (
        "~model.collision",
        "+model.collision={type: entropic, method: mlp, input_dists: [], input_observables: "
        f"[{','.join(observables)}], layer_widths: [-1,8,1], activation: relu, "
        "alpha_min: 1.99, alpha_max: 2.01}",
    )


def network_inputs(model: MLP, fields: Fields) -> torch.Tensor:
    """What the MLP's network was handed on one forward pass of *fields*."""
    captured: list[torch.Tensor] = []
    handle = model.mlp_model.register_forward_pre_hook(
        lambda _module, args: captured.append(args[0].detach().clone())
    )
    try:
        model(fields)
    finally:
        handle.remove()
    return captured[-1]


def test_a_physics_parameter_feature_is_broadcast_over_the_grid() -> None:
    """
    Features are in the order listed, density, velocity(2), temperature, prandtl:

    channel 4 carries the physics' Prandtl number, the same one the model's parameters
    hold.
    """
    model = standalone_collision_for(
        COMPRESSIBLE, *mlp_over("density", "velocity", "temperature", "prandtl")
    )
    assert isinstance(model, MLP)

    inputs = network_inputs(model, lattice_carrier(flow_observables()))

    prandtl = float(model.physics_parameters["prandtl"])
    assert prandtl == pytest.approx(0.71)
    assert inputs.shape[-1] == 5
    torch.testing.assert_close(
        inputs[:, 4], torch.full((inputs.shape[0],), prandtl, dtype=torch.float64)
    )


def test_a_parameter_feature_is_broadcast_over_the_shape_of_a_configured_observable() -> (
    None
):
    """With no density to take the grid from, ``height`` sets the broadcast shape."""
    model = standalone_collision_for(SWE, *mlp_over("height", "velocity", "reynolds"))
    assert isinstance(model, MLP)
    height = torch.tensor([[[[1.0, 1.05], [0.98, 1.02]]]], dtype=torch.float64)

    inputs = network_inputs(
        model,
        lattice_carrier(
            {"height": height, "velocity": torch.zeros(1, 2, 2, 2, dtype=torch.float64)}
        ),
    )

    # In the order listed: height, velocity(2), reynolds.
    torch.testing.assert_close(
        inputs[:, 3], torch.full((inputs.shape[0],), 1000.0, dtype=torch.float64)
    )


def test_a_sampled_observable_takes_precedence_over_the_physics_parameter() -> None:
    model = standalone_collision_for(
        COMPRESSIBLE, *mlp_over("density", "velocity", "temperature", "prandtl")
    )
    assert isinstance(model, MLP)
    observables = flow_observables()
    observables["prandtl"] = torch.full_like(observables["density"], 0.9)

    inputs = network_inputs(model, lattice_carrier(observables))

    torch.testing.assert_close(
        inputs[:, 4], torch.full((inputs.shape[0],), 0.9, dtype=torch.float64)
    )


def test_a_feature_that_is_neither_observed_nor_a_physics_scalar_is_refused() -> None:
    """``initial_conditions`` is a nested block of the case, not a number a network can
    be fed: asking for it names the missing input."""
    model = standalone_collision_for(
        COMPRESSIBLE, *mlp_over("density", "initial_conditions")
    )

    with pytest.raises(KeyError, match="initial_conditions"):
        model(lattice_carrier(flow_observables()))


def test_an_entropic_mlp_ddp_wraps_without_lazy_parameters() -> None:
    """A real DDP wrapper over the MLP: every parameter exists (none is lazy), so DDP
    can register them all."""
    logger = NeurdeProcessLog("tests.feature_channels")
    config = collision_config(
        {
            "type": "entropic",
            "method": "mlp",
            "layer_widths": [-1, 16, 8, 1],
            "input_dists": [
                "F",
                {"type": "neq", "variations": ["L2"]},
            ],
            "input_observables": ["vorticity"],
            "alpha_min": 1.0,
            "alpha_max": 3.0,
        },
        kind=EntropicMLPCollision,
    )
    lattice_config = LatticeConfig(type="D2Q9")
    model = MLP(
        config,
        lattices={"F": lattice("D2Q9")},
        lattice_config=lattice_config,
        logger=logger,
        context=grid_context((4, 4)),
    )
    assert model.mlp_model.layers[0].in_features == 11

    with single_rank_process_group():
        wrapped = ddp_wrapped(model)
        assert all(param.numel() > 0 for param in wrapped.parameters())


def test_an_mlp_on_derived_populations_only_runs_on_the_grid_of_the_stored_one() -> (
    None
):
    """The inputs may all be calculator outputs (``departure_moments`` of ``F`` and
    ``Feq``): the filter's grid is then that of a stored population, not of the first
    name in the input list."""
    carrier = nonequilibrium_carrier()
    model = standalone_collision_for(
        "testing/minimal_entropic",
        *learned_entropic_overrides(
            "mlp",
            input_dists=[
                {
                    "type": "departure_moments",
                    "variations": ["rms", "m3", "m4", "m5"],
                }
            ],
            input_observables=[],
            layer_widths=[-1, 8, 1],
        ),
    )
    assert isinstance(model, MLP)
    assert model.input_spec.input_dists[0] not in carrier.dists

    _, scale = predicted_scale(model)

    assert model.input_feature_channels() == 4
    assert scale.shape == (1, 1, 4, 4)
    assert torch.isfinite(scale).all()


def filtered_mlp(cutoff: float) -> MLP:
    """A small MLP that runs only where the departure of ``F`` from ``Feq`` has an L2
    norm of at least *cutoff*."""
    model = standalone_collision_for(
        "testing/minimal_entropic",
        *learned_entropic_overrides(
            "mlp",
            layer_widths=[-1, 8, 1],
            alpha_min=1.0,
            alpha_max=3.0,
            filter={
                "type": "threshold",
                "variable": "F",
                "calculator": {"type": "neq", "variations": ["L2"]},
                "cutoff": cutoff,
            },
        ),
    )
    assert isinstance(model, MLP)
    return model


def test_the_mlp_runs_only_where_its_filter_holds_and_the_other_cells_take_bgk() -> (
    None
):
    """Inside the filter the scale is that of the same network run on every cell; outside it
    is the BGK value 2 exactly."""
    everywhere = filtered_mlp(0.0)  # an L2 norm is never negative: every cell acts
    threshold = everywhere.filter
    assert isinstance(threshold, Threshold)
    (score,) = (
        present(threshold.calculator)
        .compute(nonequilibrium_carrier(), everywhere)
        .values()
    )
    cutoff = score.median().item()
    model = filtered_mlp(cutoff)
    everywhere.load_state_dict(model.state_dict())

    fields, reference = nonequilibrium_carrier(), nonequilibrium_carrier()
    model(fields)
    everywhere(reference)
    acts = present(model.acting_cells(nonequilibrium_carrier()))
    scale = fields.mesoscopic["entropic_scale"]

    assert acts.any()
    assert not acts.all()
    torch.testing.assert_close(acts, (score >= cutoff).reshape(acts.shape))
    assert (scale[~acts] == ELBM_BGK_ALPHA).all()
    torch.testing.assert_close(
        scale[acts], reference.mesoscopic["entropic_scale"][acts]
    )
    assert (scale[acts] != ELBM_BGK_ALPHA).all()


def test_an_mlp_without_a_filter_acts_in_every_cell() -> None:
    model = standalone_collision_for(
        "testing/minimal_entropic",
        *learned_entropic_overrides("mlp", layer_widths=[-1, 8, 1]),
    )
    assert isinstance(model, MLP)

    assert model.filter is None
    assert model.acting_cells(nonequilibrium_carrier()) is None


def obstacle_mlp(
    *, cutoff: float | None = None, evaluate_on_filtered: bool = False
) -> MLP:
    """A small MLP of a case with an obstacle, with a departure filter if *cutoff* is
    given, which gathers its acting cells (route 2) if *evaluate_on_filtered*."""
    params: dict[str, object] = {
        "layer_widths": [-1, 8, 1],
        "evaluate_on_filtered": evaluate_on_filtered,
    }
    if cutoff is not None:
        params["filter"] = {
            "type": "threshold",
            "variable": "F",
            "calculator": {"type": "neq", "variations": ["L2"]},
            "cutoff": cutoff,
        }
    model = standalone_collision_for(
        "testing/minimal_entropic",
        "+obstacles=[{kind: Box, enforcement: link_wall, low: [1, 1], high: "
        "[2, 2], wall: {type: solid_wall, momentum: stationary_noslip}}]",
        *learned_entropic_overrides("mlp", **params),
    )
    assert isinstance(model, MLP)
    return model


def masked_fields(model: MLP) -> Fields:
    """A carrier whose run mask marks the four middle cells of the grid solid."""
    carrier = nonequilibrium_carrier()
    fluid = torch.ones((1, 1, 4, 4), dtype=torch.float64)
    fluid[..., 1:3, 1:3] = 0.0
    return fields_from_model(
        model,
        dists=dict(carrier.dists),
        observables=dict(carrier.observables),
        obstacles={"fluid_mask": fluid},
        units=present(model.context.units.system.name),
    )


@pytest.mark.parametrize("cutoff", [None, 0.0], ids=["run_mask", "filter"])
@pytest.mark.parametrize(("gathers", "cells"), [(False, 16), (True, 12)])
def test_the_network_reads_the_cells_its_route_gives(
    cutoff: float | None, gathers: bool, cells: int
) -> None:
    """
    In route 1 the network computes every cell, so that a compiled step stays whole.

    In route 2 it runs on the acting cells alone, here the 12 fluid cells of 16, with a
    filter and with the run mask alone.
    """
    model = obstacle_mlp(cutoff=cutoff, evaluate_on_filtered=gathers)

    assert network_inputs(model, masked_fields(model)).shape[0] == cells


@pytest.mark.parametrize("cutoff", [None, 0.0], ids=["run_mask", "filter"])
def test_the_two_routes_give_the_same_scale(cutoff: float | None) -> None:
    """To roundoff: a network of another number of rows may round differently."""
    every = obstacle_mlp(cutoff=cutoff, evaluate_on_filtered=False)
    gathered = obstacle_mlp(cutoff=cutoff, evaluate_on_filtered=True)
    gathered.load_state_dict(every.state_dict())
    scales = []
    for model in (every, gathered):
        fields = masked_fields(model)
        model(fields)
        scales.append(fields.mesoscopic["entropic_scale"])

    torch.testing.assert_close(scales[1], scales[0], rtol=0, atol=1e-14)


@pytest.mark.parametrize("gathers", [False, True], ids=["route1", "route2"])
def test_a_nan_in_a_solid_cell_reaches_no_fluid_value_and_no_gradient(
    gathers: bool,
) -> None:
    model = obstacle_mlp(evaluate_on_filtered=gathers)
    scales, gradients = [], []
    for value in (None, torch.nan):
        fields = masked_fields(model)
        if value is not None:
            density = fields.observables["density"].clone()
            density[0, 0, 1, 1] = value
            fields.observables["density"] = density
        model.zero_grad()
        model(fields)
        scale = fields.mesoscopic["entropic_scale"]
        scale.sum().backward()
        scales.append(scale.detach())
        gradients.append(
            torch.cat([present(p.grad).flatten() for p in model.parameters()])
        )

    assert torch.equal(scales[0], scales[1])
    assert torch.isfinite(gradients[0]).all()
    assert gradients[0].any()
    torch.testing.assert_close(gradients[1], gradients[0])


def test_alone_it_measures_from_what_the_recipe_loads_and_collides_nothing() -> None:
    """
    The batch of the default MLP's collision task holds ``F`` and the observables.

    It holds no ``Feq`` and no viscous time. The forward needs nothing more (M21 of the
    filter plan: the ``repair_output`` reads nothing new).
    """
    model = standalone_collision_for(
        "testing/minimal_entropic",
        *learned_entropic_overrides("mlp", layer_widths=[-1, 8, 1]),
    )
    fields = nonequilibrium_carrier()
    del fields.dists["Feq"]

    model(fields)

    scale = fields.mesoscopic["entropic_scale"]
    assert scale.shape == (1, 1, 4, 4)
    assert torch.isfinite(scale).all()
    assert set(fields.dists) == {"F"}

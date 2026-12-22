# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The learned stabilizer MLP (`neurde.solver.lbm.collisions.entropic.learned.mlp`) as `get_model`
builds it from a composed case: how a physics parameter (a Reynolds or Prandtl number)
becomes an input channel, and which a sampled field overrides.
"""

from __future__ import annotations

import pytest
import torch
from neurde.config.collisions.entropic.learned.mlp import EntropicMLPCollision
from neurde.config.common.lattice import LatticeConfig
from neurde.fields import Fields
from neurde.logging import NeurdeProcessLog
from neurde.solver.lbm.collisions.entropic.learned.mlp import MLP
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
from tests.support.solvers import learned_stabilizer_overrides, stabilizer_for

COMPRESSIBLE = "testing/minimal_compressible"
SWE = "testing/minimal_swe"


def mlp_over(*observables: str) -> tuple[str, ...]:
    """Overrides that make a case's trained stabilizer a small MLP on *observables*."""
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
    model = stabilizer_for(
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
    model = stabilizer_for(SWE, *mlp_over("height", "velocity", "reynolds"))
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
    model = stabilizer_for(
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
    model = stabilizer_for(COMPRESSIBLE, *mlp_over("density", "initial_conditions"))

    with pytest.raises(KeyError, match="initial_conditions"):
        model(lattice_carrier(flow_observables()))


def test_a_learned_stabilizer_model_refuses_to_run_without_features() -> None:
    """The base contract lets a stabilizer run on no features (the numeric ones); a
    learned one has nothing to predict from and names itself."""
    model = stabilizer_for(COMPRESSIBLE, *mlp_over("density"))
    fields = lattice_carrier(flow_observables())

    with pytest.raises(ValueError, match="MLP is learned and needs its features"):
        model.stabilize(fields, features=None, mask=torch.ones(1, dtype=torch.bool))


def test_stabilizer_mlp_ddp_wraps_without_lazy_parameters() -> None:
    """A real DDP wrapper over the MLP: every parameter exists (none is lazy), so DDP
    can register them all."""
    logger = NeurdeProcessLog("tests.feature_channels")
    model_config = collision_config(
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
        model_config=model_config,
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
    model = stabilizer_for(
        "testing/minimal_stabilizer",
        *learned_stabilizer_overrides(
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
    model = stabilizer_for(
        "testing/minimal_stabilizer",
        *learned_stabilizer_overrides(
            "mlp",
            layer_widths=[-1, 8, 1],
            alpha_min=1.0,
            alpha_max=3.0,
            filter_config={
                "function": {"type": "neq", "variations": ["L2"]},
                "cutoff": cutoff,
            },
        ),
    )
    assert isinstance(model, MLP)
    return model


def test_the_mlp_runs_only_where_its_filter_holds_and_the_other_cells_keep_alpha_init() -> (
    None
):
    scorer = filtered_mlp(0.0)
    (score,) = (
        present(scorer.inner_filter).compute(nonequilibrium_carrier(), scorer).values()
    )
    cutoff = score.median().item()

    model = filtered_mlp(cutoff)
    fields = nonequilibrium_carrier()
    model(fields)
    acts = model.filter(fields)
    scale = fields.mesoscopic["stability_scale"]
    alpha_init = model.model_config.alpha_init

    assert model.do_filter
    assert acts.any()
    assert not acts.all()
    torch.testing.assert_close(acts, score.reshape(acts.shape) >= cutoff)
    torch.testing.assert_close(scale[~acts], torch.full_like(scale[~acts], alpha_init))
    assert (scale[acts] != alpha_init).all()


def test_an_mlp_without_a_filter_acts_in_every_cell() -> None:
    model = stabilizer_for(
        "testing/minimal_stabilizer",
        *learned_stabilizer_overrides("mlp", layer_widths=[-1, 8, 1]),
    )
    assert isinstance(model, MLP)

    assert not model.do_filter
    assert model.filter(nonequilibrium_carrier()).all()

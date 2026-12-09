# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The kinetic and the vanilla transformer surrogates:
`neurde/solver/surrogate/models/kinetic_transformer.py`.

The kinetic transformer conserves the mass and the momentum of the grid by construction,
so the tests draw random weights, which move the state, and read what stays fixed. The
vanilla transformer has the same hidden stream and no constraint: it is the control.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
from neurde.config.components.solver import SurrogateSolverConfig
from neurde.config.components.surrogate import (
    KineticTransformerSurrogateModelConfig,
    VanillaTransformerSurrogateModelConfig,
)
from neurde.solver.surrogate.models.kinetic_transformer import (
    FluxTransport,
    KineticTransformerNet,
    KineticTransformerSolver,
    ObservableLift,
    VanillaTransformerNet,
    VanillaTransformerSolver,
    fold_periodic,
    unfold_periodic,
)
from neurde.solver.surrogate.network import NetworkSurrogate
from pydantic import ValidationError
from tests.support.assertions import narrow
from tests.support.cases import compose_case, solver_config_of
from tests.support.solvers import surrogate_for
from tests.support.training import accumulate_gradients, trainer_for
from torch import nn

CASE = "testing/minimal_compressible"
SMALL = (
    "++surrogate.physics_scale=0.0577",
    "++surrogate.d_model=16",
    "++surrogate.n_heads=2",
    "++surrogate.n_layers=2",
    "++surrogate.n_position_harmonics=2",
)
KINETIC = ("++surrogate.window_radius=2", "++surrogate.key_dim=8")
OVERRIDES = {"kinetic_transformer": SMALL + KINETIC, "transformer": SMALL}
SOLVERS = {
    "kinetic_transformer": KineticTransformerSolver,
    "transformer": VanillaTransformerSolver,
}
GRID = (12, 12)


def built(model: str, *overrides: str) -> NetworkSurrogate:
    """The solver of *model* in double precision, on a small network."""
    solver = surrogate_for(
        CASE, *OVERRIDES[model], *overrides, "precision.dtype=float64", model=model
    )
    return narrow(solver, NetworkSurrogate)


def random_observables(batch: int = 2) -> torch.Tensor:
    """A density near 1 and a slow velocity, shape ``(batch, 3, *GRID)``, in float64."""
    generator = torch.Generator().manual_seed(0)
    observables = torch.rand(batch, 3, *GRID, dtype=torch.float64, generator=generator)
    observables[:, 0] = 1 + 0.01 * (observables[:, 0] - 0.5)
    observables[:, 1:] = 0.05 * (observables[:, 1:] - 0.5)
    return observables


def totals(observables: torch.Tensor) -> torch.Tensor:
    """The mass and the momentum of each sample, shape ``(batch, 3)``."""
    density = observables[:, :1]
    return torch.cat([density, density * observables[:, 1:]], dim=1).sum(dim=(2, 3))


def with_random_weights(network: nn.Module, scale: float = 0.1) -> nn.Module:
    """Give every parameter that starts at zero a random value, so the step is not a
    hold."""
    generator = torch.Generator().manual_seed(1)
    with torch.no_grad():
        for parameter in network.parameters():
            if not parameter.any():
                parameter.copy_(
                    scale * torch.randn(parameter.shape, generator=generator)
                )
    return network


@pytest.mark.parametrize("model", ["kinetic_transformer", "transformer"])
def test_compose_builds_the_solver_with_float32_parameters_and_float64_features(
    model: str,
) -> None:
    solver = built(model)

    assert isinstance(solver, SOLVERS[model])
    assert solver.network_input_dtype == torch.float64
    assert {p.dtype for p in solver.network.parameters()} == {torch.float32}


def test_a_lift_followed_by_a_projection_returns_the_observables() -> None:
    lift = narrow(built("kinetic_transformer").network, KineticTransformerNet).lift
    observables = random_observables()

    assert torch.allclose(
        lift.moments(lift.populations(observables)), observables, atol=1e-12
    )


def step(solver: NetworkSurrogate, observables: torch.Tensor) -> torch.Tensor:
    """The observables one call of *solver* gives, shape ``(batch, 3, *GRID)``."""
    fields = solver.make_fields(
        observables={
            "density": observables[:, :1].clone(),
            "velocity": observables[:, 1:].clone(),
            "time_index": 0,
            "dt": 1.0,
            "time": torch.tensor(0.0, dtype=torch.float64),
        }
    )
    with torch.no_grad():
        out = solver.predict(fields)
    return torch.cat([out.observables["density"], out.observables["velocity"]], dim=1)


@pytest.mark.parametrize("model", ["kinetic_transformer", "transformer"])
def test_an_untrained_network_holds_the_state(model: str) -> None:
    solver = built(model)
    solver.eval()
    observables = random_observables()

    assert torch.allclose(step(solver, observables), observables, atol=1e-12)


def test_the_kinetic_transformer_conserves_mass_and_momentum_with_random_weights() -> (
    None
):
    """The drift is round-off of float64, with float32 parameters and a state that
    moves."""
    network = with_random_weights(built("kinetic_transformer").network).eval()
    observables = random_observables()

    with torch.no_grad():
        out = network(observables)

    assert (out - observables).abs().max() > 1e-5
    assert (totals(out) - totals(observables)).abs().max() < 1e-11


def test_the_vanilla_transformer_does_not_conserve() -> None:
    solver = built("transformer")
    with_random_weights(solver.network)
    solver.eval()
    observables = random_observables()

    out = step(solver, observables)

    assert (totals(out) - totals(observables)).abs().max() > 1e-6


def physics_oracle(solver: NetworkSurrogate, observables: torch.Tensor) -> torch.Tensor:
    """The vanilla step as it was written before the base scaled it: the network scaled
    the observables by the Mach number and the reference velocity, added its head, and
    scaled back."""
    network = narrow(solver.network, VanillaTransformerNet)
    mach, speed = network.lift.mach, network.lift.speed
    scaled = torch.cat(
        [(observables[:, :1] - 1) / mach**2, observables[:, 1:] / speed], dim=1
    )
    populations = network.lift.scale_populations(network.lift.populations(observables))
    dtype = network.stream.dtype
    x = network.stream.tokens(scaled.to(dtype), populations.to(dtype))
    for layer in range(len(network.stream.blocks)):
        x = network.stream.block(layer, x, populations.to(dtype), GRID)
    change = network.head(x).transpose(1, 2).reshape(scaled.shape).to(scaled.dtype)
    both = scaled + change
    return torch.cat([1 + both[:, :1] * mach**2, both[:, 1:] * speed], dim=1)


def test_the_vanilla_step_is_the_residual_of_the_physics_scales() -> None:
    """At the defaults the base's formulation is the one that the network used to carry
    inside: the physics scale in, a residual head, the physics scale out."""
    solver = built("transformer")
    with_random_weights(solver.network)
    solver.eval()
    observables = random_observables()

    out = step(solver, observables)

    assert (out - observables).abs().max() > 1e-5
    torch.testing.assert_close(
        out, physics_oracle(solver, observables), atol=1e-12, rtol=0
    )


def test_the_vanilla_transformer_reads_whatever_input_map_it_is_given() -> None:
    """
    A z-score with the statistics of the physics scale is the physics map, so the step
    does not change.

    Other statistics change the tokens and so the step, and the lifted populations still
    come from the physical observables.
    """
    physics = built("transformer")
    with_random_weights(physics.network)
    network = narrow(physics.network, VanillaTransformerNet)
    mach, speed = network.lift.mach, network.lift.speed
    same = (
        "++surrogate.representation.input.kind=zscore",
        "++surrogate.representation.input.mean=[1.0,0.0,0.0]",
        f"++surrogate.representation.input.std=[{mach**2},{speed},{speed}]",
    )
    zscore = built("transformer", *same)
    zscore.network.load_state_dict(physics.network.state_dict())
    other = built(
        "transformer",
        *(same[:2] + ("++surrogate.representation.input.std=[0.5,0.5,0.5]",)),
    )
    other.network.load_state_dict(physics.network.state_dict())
    observables = random_observables()

    for solver in (physics, zscore, other):
        solver.eval()

    torch.testing.assert_close(
        step(zscore, observables), step(physics, observables), atol=1e-12, rtol=0
    )
    assert (step(other, observables) - step(physics, observables)).abs().max() > 1e-6


def test_the_output_scale_of_the_vanilla_transformer_multiplies_its_answer() -> None:
    physics = built("transformer")
    with_random_weights(physics.network)
    unit = built("transformer", "++surrogate.representation.output.kind=none")
    unit.network.load_state_dict(physics.network.state_dict())
    network = narrow(physics.network, VanillaTransformerNet)
    sizes = torch.tensor(
        [network.lift.mach**2, network.lift.speed, network.lift.speed],
        dtype=torch.float64,
    ).reshape(1, 3, 1, 1)
    observables = random_observables()
    for solver in (physics, unit):
        solver.eval()

    torch.testing.assert_close(
        step(physics, observables) - observables,
        (step(unit, observables) - observables) * sizes,
        atol=1e-12,
        rtol=0,
    )


def test_every_parameter_of_the_kinetic_transformer_receives_a_gradient() -> None:
    """A collision after the last transport lies in the kernel of the moment map, so it
    cannot change the output: the network has no such collision, and no parameter is
    dead."""
    network = narrow(built("kinetic_transformer").network, KineticTransformerNet)
    with_random_weights(network)
    observables = random_observables()

    loss = (network(observables) - 1.01 * observables).pow(2).mean()
    loss.backward()

    assert len(network.collisions) == len(network.transports) - 1
    assert [
        name
        for name, parameter in network.named_parameters()
        if parameter.grad is None or not parameter.grad.any()
    ] == []


def test_the_transport_conserves_every_population() -> None:
    transport = FluxTransport(n_populations=9, d_model=8, key_dim=4, radius=2).double()
    with torch.no_grad():
        transport.gate.copy_(torch.randn(9, 1, 1, 1, dtype=torch.float64))
    populations = torch.rand(2, 9, *GRID, dtype=torch.float64)
    hidden = torch.randn(2, 8, *GRID, dtype=torch.float64)

    moved = transport(populations, hidden)

    assert (moved - populations).abs().max() > 1e-3
    assert torch.allclose(
        moved.sum(dim=(2, 3)), populations.sum(dim=(2, 3)), atol=1e-12
    )


def test_a_fold_is_the_transpose_of_an_unfold() -> None:
    radius = 2
    amounts = torch.rand(2, 9, (2 * radius + 1) ** 2, *GRID, dtype=torch.float64)
    field = torch.rand(2, 9, *GRID, dtype=torch.float64)

    forward = (amounts * unfold_periodic(field, radius)).sum()
    backward = (fold_periodic(amounts, radius) * field).sum()

    assert torch.allclose(forward, backward)


def test_a_grid_smaller_than_the_window_is_refused() -> None:
    network = built("kinetic_transformer").network

    with pytest.raises(ValueError, match="smaller than the transport radius"):
        network(torch.ones(1, 3, 1, 1, dtype=torch.float64))


def test_the_vanilla_head_and_the_collision_start_at_zero() -> None:
    vanilla = narrow(built("transformer").network, VanillaTransformerNet)
    kinetic = narrow(built("kinetic_transformer").network, KineticTransformerNet)

    assert not vanilla.head.weight.any()
    assert all(not narrow(t, FluxTransport).gate.any() for t in kinetic.transports)
    assert all(not c[-1].weight.any() for c in kinetic.collisions)  # ty: ignore[not-subscriptable]


def test_a_state_in_another_order_is_refused() -> None:
    with pytest.raises(ValueError, match="in this order"):
        built("kinetic_transformer", "++surrogate.observables=[velocity,density]")


def test_a_shifted_lattice_is_refused() -> None:
    with pytest.raises(ValueError, match="shifted"):
        built("kinetic_transformer", "++case.lattice.shifts=[0.3,0.0]")


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"dists": ["F"]}, "dists must be empty"),
        ({"history": 2}, "history must be 1"),
        ({"physics_scale": None}, "physics_scale"),
        ({"d_model": 10, "n_heads": 4}, "does not divide into 4 heads"),
        ({"time_conditioning": "channel"}, "does not read the time"),
        ({"n_dim": 3}, "convolves 2 spatial axes"),
        ({"use_periodic_bc": False}, "use_periodic_bc"),
    ],
)
@pytest.mark.parametrize(
    "block",
    [KineticTransformerSurrogateModelConfig, VanillaTransformerSurrogateModelConfig],
)
def test_a_config_that_the_network_cannot_read_is_refused(
    block: type[
        KineticTransformerSurrogateModelConfig | VanillaTransformerSurrogateModelConfig
    ],
    change: dict[str, object],
    message: str,
) -> None:
    fields: dict[str, object] = {
        "n_dim": 2,
        "channels": 3,
        "observables": ["density", "velocity"],
        "physics_scale": 0.0577,
    }

    with pytest.raises(ValidationError, match=message):
        block.model_validate({**fields, **change})


@pytest.mark.parametrize(
    ("model", "block"),
    [
        ("kinetic_transformer", KineticTransformerSurrogateModelConfig),
        ("transformer", VanillaTransformerSurrogateModelConfig),
    ],
)
def test_the_preset_composes_to_the_observable_state_of_the_case(
    model: str,
    block: type[
        KineticTransformerSurrogateModelConfig | VanillaTransformerSurrogateModelConfig
    ],
) -> None:
    run_cfg = compose_case(
        CASE,
        ["solver=surrogate", f"surrogate={model}", "++surrogate.physics_scale=0.0577"],
        task="train_surrogate",
    )
    config = solver_config_of(run_cfg, SurrogateSolverConfig).model

    assert isinstance(config, block)
    assert (config.channels, config.output_observables) == (3, ["density", "velocity"])


def test_the_lift_is_the_polynomial_equilibrium_of_its_lattice() -> None:
    lift = narrow(built("kinetic_transformer").network, KineticTransformerNet).lift
    observables = random_observables()

    populations = lift.populations(observables)

    assert isinstance(lift, ObservableLift)
    assert torch.allclose(populations.sum(1, keepdim=True), observables[:, :1])
    assert (populations > 0).all()


def test_the_solver_step_conserves_the_totals_of_the_carrier_over_several_steps() -> (
    None
):
    """The formulation around the network adds nothing: the carrier's totals stay fixed."""
    torch.manual_seed(0)
    solver = built("kinetic_transformer")
    with_random_weights(solver.network, scale=0.02)
    observables = random_observables(batch=1)
    fields = solver.make_fields(
        observables={
            "density": observables[:, :1].clone(),
            "velocity": observables[:, 1:].clone(),
            "time_index": 0,
            "dt": 1.0,
            "time": torch.tensor(0.0, dtype=torch.float64),
        }
    )
    start = totals(observables)

    with torch.no_grad():
        for _ in range(5):
            solver.predict(fields)

    now = torch.cat(
        [fields.observables["density"], fields.observables["velocity"]], dim=1
    )
    assert 1e-5 < (now - observables).abs().max() < 10
    assert (totals(now) - start).abs().max() < 1e-10


@pytest.mark.parametrize("model", ["kinetic_transformer", "transformer"])
def test_a_thinned_rollout_trains_the_network(tmp_path: Path, model: str) -> None:
    trainer, net = trainer_for(
        CASE,
        f"surrogate={model}",
        *OVERRIDES[model],
        task="train_surrogate",
        tmp_path=tmp_path,
        rollout_io={"save_every_n": 3},
        batch_size=2,
        grid=(16, 16),
    )
    sample = next(iter(trainer.train_loader)).to(trainer.device)

    net.zero_grad()
    loss = accumulate_gradients(trainer, net, sample)

    assert loss == loss
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in net.parameters())


def test_a_thinned_rollout_trains_under_geometric_augmentation(tmp_path: Path) -> None:
    """A sample carries the tables of its horizon, which no symmetry of the box
    moves."""
    trainer, net = trainer_for(
        CASE,
        "surrogate=kinetic_transformer",
        "augmentation=geometric",
        *OVERRIDES["kinetic_transformer"],
        task="train_surrogate",
        tmp_path=tmp_path,
        rollout_io={"save_every_n": 3},
        batch_size=2,
        grid=(16, 16),
    )
    sample = next(iter(trainer.train_loader)).to(trainer.device)

    net.zero_grad()
    loss = accumulate_gradients(trainer, net, sample)

    assert loss == loss
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in net.parameters())


@pytest.mark.parametrize(
    "change",
    [
        {"representation": {"input": {"kind": "zscore", "mean": [0.0], "std": [1.0]}}},
        {"representation": {"output": {"kind": "none"}}},
        {"output": "residual"},
    ],
    ids=["input-map", "output-scale", "residual-form"],
)
def test_the_kinetic_transformer_keeps_the_units_of_its_transports(
    change: dict[str, object],
) -> None:
    """The network returns the next state, so no scale or form wraps it."""
    fields: dict[str, object] = {
        "n_dim": 2,
        "channels": 3,
        "observables": ["density", "velocity"],
        "physics_scale": 0.0577,
    }

    with pytest.raises(ValidationError, match="representation|output"):
        KineticTransformerSurrogateModelConfig.model_validate({**fields, **change})

# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""The block CNN surrogate (`neurde/solver/surrogate/models/block_cnn.py`): its build and
forward."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import pytest
import torch
from neurde.config.components.solver import SurrogateSolverConfig
from neurde.config.components.surrogate import (
    BlockCNNSurrogateModelConfig,
    FNOSurrogateModelConfig,
)
from neurde.fields import Fields
from neurde.lattice import Lattice
from neurde.solver.base import BaseSolver
from neurde.solver.surrogate.models.block_cnn import BlockCNNSolver
from neurde.solver.surrogate.rollout import SurrogateRollout
from neurde.solver.surrogate.solver import SurrogateSolver
from neurde.utils.tensor import default_dtype
from pydantic import ValidationError
from tests.support.assertions import narrow
from tests.support.cases import compose_case, solver_config_of
from tests.support.solvers import surrogate_for

CASE = "testing/minimal_compressible"
POPULATIONS = ("++surrogate.dists=[F]", "++surrogate.observables=[]")


def test_block_cnn_compose_builds_hosted_solver() -> None:
    solver = surrogate_for(CASE, *POPULATIONS, model="block_cnn")

    assert isinstance(solver, BaseSolver)
    assert isinstance(solver, BlockCNNSolver)
    assert solver.block_size == 4
    assert isinstance(solver, SurrogateSolver)
    assert isinstance(solver.rollout_entry, SurrogateRollout)


def test_block_cnn_predict_residual_shape() -> None:
    solver = surrogate_for(
        CASE,
        *POPULATIONS,
        "++surrogate.hidden_channels=8",
        "++surrogate.n_layers=2",
        "precision.dtype=float32",
        model="block_cnn",
    )
    solver = narrow(solver, SurrogateSolver)
    b, q, ny, nx = 1, 9, 48, 48
    fields = solver.make_fields(
        dists={"F": torch.randn(b, q, ny, nx, dtype=torch.float32)},
        observables={
            "time_index": 0,
            "dt": 1.0,
            "time": torch.tensor(0.0, dtype=torch.float32),
        },
    )
    f0 = fields.dists["F"].clone()

    out = solver.predict(fields)

    assert out.dists["F"].shape == (b, q, ny, nx)
    assert not torch.allclose(out.dists["F"], f0)


@pytest.mark.parametrize("periodic", [True, False])
def test_a_periodic_block_cnn_commutes_with_a_shift_at_every_depth(
    periodic: bool,
) -> None:
    """
    Every convolution wraps around the domain, not only the first.

    A circular pad of the input alone leaves the zero padding of the deeper convolutions
    to cut the wrap, so cells near the edge differ under a shift.
    """
    solver = surrogate_for(
        CASE,
        "++surrogate.dists=[]",
        "++surrogate.observables=[density,velocity]",
        "++surrogate.hidden_channels=8",
        "++surrogate.n_layers=6",
        f"++surrogate.use_periodic_bc={str(periodic).lower()}",
        "precision.dtype=float32",
        model="block_cnn",
    )
    network = narrow(solver, BlockCNNSolver).network.eval()
    generator = torch.Generator().manual_seed(0)
    with torch.no_grad():
        for parameter in network.parameters():
            parameter.copy_(0.3 * torch.randn(parameter.shape, generator=generator))
        x = torch.randn(1, 3, 16, 16, generator=generator)
        shifted_input = network(torch.roll(x, (3, 5), (2, 3)))
        shifted_output = torch.roll(network(x), (3, 5), (2, 3))

    commutes = torch.allclose(shifted_input, shifted_output, atol=1e-4)
    assert commutes is periodic


def test_a_surrogate_is_sized_from_the_components_its_physics_declares() -> None:
    """
    The acoustic physics records the momentum density, a vector, beside the velocity:

    a model sized from the case counts a channel per axis for each, and the block CNN,
    which sums the channels of the observables it is given, agrees with what the case
    says.
    """
    fno = compose_case(
        "testing/minimal", ["task=train_surrogate", "solver=surrogate", "surrogate=fno"]
    )
    solver = surrogate_for(
        "testing/minimal",
        "++surrogate.dists=[F]",
        "++surrogate.observables=[density,momentum_density,velocity]",
        model="block_cnn",
    )

    model = narrow(
        solver_config_of(fno, SurrogateSolverConfig).model, FNOSurrogateModelConfig
    )
    assert model.channels == 1 + 2 + 2 + 1 + 1
    assert isinstance(solver, BlockCNNSolver)
    assert solver.channels == 9 + 1 + 2 + 2


PHYSICS_SCALE = 0.1 / 3**0.5
"""``Ma * c_s`` of a Mach 0.1 flow on D2Q9, in lattice units."""


class _Probe(torch.nn.Module):
    """A stand-in network that records what it is given and answers *answer*."""

    def __init__(self, answer: float | None, out_channels: int | None = None) -> None:
        super().__init__()
        self.answer = answer
        self.out_channels = out_channels
        self.seen: torch.Tensor | None = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        self.seen = x
        y = x if self.out_channels is None else x[:, : self.out_channels]
        return y if self.answer is None else torch.full_like(y, self.answer)


def _lattice_of(solver: BlockCNNSolver) -> Lattice:
    assert solver.lattice is not None
    return solver.lattice


def _populations_through(
    probe: _Probe, *overrides: str
) -> tuple[torch.Tensor, torch.Tensor, BlockCNNSolver]:
    """The populations a block CNN with the *probe* for network is given, and
    returns."""
    solver = surrogate_for(
        CASE,
        *POPULATIONS,
        "++surrogate.use_periodic_bc=false",
        *overrides,
        model="block_cnn",
    )
    solver = narrow(solver, SurrogateSolver)
    assert isinstance(solver, BlockCNNSolver)
    solver.register_module("network", probe)
    numeric = solver.numeric
    f = numeric.tensor(torch.rand(1, 9, 6, 6)) / 9 + 1 / 9
    fields = solver.make_fields(
        dists={"F": f.clone()},
        observables={"time_index": 0, "dt": 1.0, "time": numeric.tensor(0.0)},
    )
    return f, solver.predict(fields).dists["F"], solver


def test_the_physics_representation_hands_the_network_the_deviation_from_rest() -> None:
    probe = _Probe(answer=None)
    f, _, solver = _populations_through(
        probe,
        "++surrogate.representation.input.kind=physics",
        f"++surrogate.physics_scale={PHYSICS_SCALE}",
    )
    w = _lattice_of(solver).static_weights.reshape(1, -1, 1, 1)

    assert probe.seen is not None
    expected = (f - w) / (w.sqrt() * PHYSICS_SCALE)
    torch.testing.assert_close(probe.seen.to(f.dtype), expected, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize(
    ("overrides", "scale_of"),
    [
        ((), lambda w: torch.ones_like(w)),
        (
            ("++surrogate.representation.input.kind=center",),
            lambda w: torch.ones_like(w),
        ),
        (
            (
                "++surrogate.representation.input.kind=physics",
                f"++surrogate.physics_scale={PHYSICS_SCALE}",
            ),
            lambda w: w.sqrt() * PHYSICS_SCALE,
        ),
    ],
    ids=["raw", "center", "physics"],
)
def test_the_residual_is_read_back_in_the_units_of_the_representation(
    overrides: tuple[str, ...], scale_of: Callable[[torch.Tensor], torch.Tensor]
) -> None:
    """A network answering one unit in every channel moves a population by the size of
    the scale it was trained in, whatever the representation."""
    f, out, solver = _populations_through(_Probe(answer=1.0), *overrides)
    w = _lattice_of(solver).static_weights.reshape(1, -1, 1, 1)

    torch.testing.assert_close(out - f, scale_of(w).expand_as(f))


def test_the_zscore_representation_uses_the_statistics_it_is_given() -> None:
    mean = [0.01 * i for i in range(9)]
    std = [0.1 * (i + 1) for i in range(9)]
    probe = _Probe(answer=1.0)
    f, out, _ = _populations_through(
        probe,
        "++surrogate.representation.input.kind=zscore",
        f"++surrogate.representation.input.mean={mean}",
        f"++surrogate.representation.input.std={std}",
    )
    m = torch.tensor(mean, dtype=f.dtype).reshape(1, -1, 1, 1)
    s = torch.tensor(std, dtype=f.dtype).reshape(1, -1, 1, 1)

    assert probe.seen is not None
    torch.testing.assert_close(
        probe.seen.to(f.dtype), (f - m) / s, atol=1e-5, rtol=1e-5
    )
    torch.testing.assert_close(out - f, s.expand_as(f))


def test_the_output_scale_does_not_depend_on_the_input_scale() -> None:
    """The input map divides the input and the output scale multiplies the answer, so a
    run can change one and keep the other."""
    probe = _Probe(answer=1.0)
    f, out, solver = _populations_through(
        probe,
        "++surrogate.representation.input.kind=raw",
        "++surrogate.representation.output.kind=physics",
        f"++surrogate.physics_scale={PHYSICS_SCALE}",
    )
    w = _lattice_of(solver).static_weights.reshape(1, -1, 1, 1)

    assert probe.seen is not None
    torch.testing.assert_close(probe.seen.to(f.dtype), f, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(out - f, (w.sqrt() * PHYSICS_SCALE).expand_as(f))

    probe = _Probe(answer=1.0)
    f, out, solver = _populations_through(
        probe,
        "++surrogate.representation.input.kind=physics",
        "++surrogate.representation.output.kind=none",
        f"++surrogate.physics_scale={PHYSICS_SCALE}",
    )
    w = _lattice_of(solver).static_weights.reshape(1, -1, 1, 1)

    assert probe.seen is not None
    torch.testing.assert_close(
        probe.seen.to(f.dtype),
        (f - w) / (w.sqrt() * PHYSICS_SCALE),
        atol=1e-5,
        rtol=1e-5,
    )
    torch.testing.assert_close(out - f, torch.ones_like(f))


def test_an_increment_scale_multiplies_each_predicted_channel_by_its_statistic() -> (
    None
):
    std = [0.001 * (i + 1) for i in range(9)]
    f, out, _ = _populations_through(
        _Probe(answer=1.0),
        "++surrogate.representation.output.kind=increment",
        f"++surrogate.representation.output.std={std}",
    )

    torch.testing.assert_close(
        out - f, torch.tensor(std, dtype=f.dtype).reshape(1, -1, 1, 1).expand_as(f)
    )


def test_an_increment_scale_that_does_not_fit_the_prediction_is_refused_at_build() -> (
    None
):
    with pytest.raises(ValueError, match="predicts"):
        surrogate_for(
            CASE,
            *POPULATIONS,
            "++surrogate.representation.output.kind=increment",
            "++surrogate.representation.output.std=[0.1, 0.1]",
            model="block_cnn",
        )


def test_the_physics_scaling_makes_the_conserved_moments_orthogonal() -> None:
    """With ``g_i = (f_i - w_i) / sqrt(w_i)`` the mass and momentum directions are
    ``sqrt(w_i)`` and ``sqrt(w_i) c_i``: orthogonal and of norm ``sqrt(rho)`` and
    ``sqrt(rho) c_s`` (the D2Q9 moment identities ``sum w = 1``, ``sum w c = 0``,
    ``sum w c c = c_s^2 I``), so the macroscopic projection is an
    orthogonal projection in the network's channel space."""
    _, _, solver = _populations_through(
        _Probe(answer=None),
        "++surrogate.representation.input.kind=physics",
        f"++surrogate.physics_scale={PHYSICS_SCALE}",
    )
    root_w = solver.input_scale.flatten() / PHYSICS_SCALE
    c = _lattice_of(solver).velocities
    directions = torch.cat([root_w[:, None], root_w[:, None] * c], dim=1)
    gram = directions.T @ directions

    cs2 = 1 / 3
    torch.testing.assert_close(
        gram, torch.diag(torch.tensor([1.0, cs2, cs2], dtype=gram.dtype))
    )


@pytest.mark.parametrize(
    "fields",
    [
        {"representation": {"input": {"kind": "zscore"}}},
        {
            "representation": {
                "input": {"kind": "zscore", "mean": [0.0] * 9, "std": [1.0] * 8}
            }
        },
        {"representation": {"input": {"kind": "physics"}}},
        {"representation": {"input": {"kind": "physics"}}, "physics_scale": 0.0},
        {"representation": {"output": {"kind": "physics"}}},
        {"representation": {"output": {"kind": "increment"}}},
        {"representation": {"output": {"kind": "none", "std": [1.0] * 9}}},
        {"representation": {"input": {"kind": "raw", "mean": [0.0] * 9}}},
    ],
    ids=[
        "no-stats",
        "stats-differ-in-length",
        "no-scale",
        "scale-not-positive",
        "output-physics-no-scale",
        "increment-no-std",
        "std-without-increment",
        "mean-without-zscore",
    ],
)
def test_a_representation_without_what_it_needs_is_refused_at_compose(
    fields: dict[str, Any],
) -> None:
    with pytest.raises(ValidationError):
        BlockCNNSurrogateModelConfig(
            type="block_cnn",
            hidden_channels=8,
            n_dim=2,
            channels=9,
            dists=["F"],
            **fields,
        )


def test_a_representation_that_does_not_fit_the_populations_is_refused_at_build() -> (
    None
):
    with pytest.raises(ValueError, match="channels"):
        surrogate_for(
            CASE,
            *POPULATIONS,
            "++surrogate.representation.input.kind=zscore",
            "++surrogate.representation.input.mean=[0.0, 0.0]",
            "++surrogate.representation.input.std=[1.0, 1.0]",
            model="block_cnn",
        )


def _windowed(
    probe: _Probe, *overrides: str
) -> tuple[BlockCNNSolver, Callable[..., Fields]]:
    """A block CNN on *probe* and a builder of the carriers it steps."""
    solver = surrogate_for(
        CASE,
        *POPULATIONS,
        "++surrogate.use_periodic_bc=false",
        *overrides,
        model="block_cnn",
    )
    solver = narrow(solver, SurrogateSolver)
    assert isinstance(solver, BlockCNNSolver)
    solver.register_module("network", probe)

    def fields(**dists: torch.Tensor) -> Fields:
        return solver.make_fields(
            dists=dists,
            observables={
                "time_index": 0,
                "dt": 1.0,
                "time": solver.numeric.tensor(0.0),
            },
        )

    return solver, fields


@pytest.mark.parametrize("history_input", ["frames", "differences"])
def test_the_network_sees_the_window_and_the_window_moves_back(
    history_input: str,
) -> None:
    probe = _Probe(answer=None, out_channels=9)
    solver, fields = _windowed(
        probe,
        "++surrogate.history=3",
        f"++surrogate.history_input={history_input}",
        "++surrogate.history_scale=100.0",
    )
    assert solver.channels == 27
    f0, f1, f2 = (solver.numeric.tensor(torch.rand(1, 9, 6, 6)) for _ in range(3))

    out = solver.predict(fields(F=f0, F_lag1=f1, F_lag2=f2))

    expected = (
        torch.cat([f0, f1, f2], dim=1)
        if history_input == "frames"
        else torch.cat([f0, (f0 - f1) * 100.0, (f1 - f2) * 100.0], dim=1)
    )
    assert probe.seen is not None
    torch.testing.assert_close(
        probe.seen.to(expected.dtype), expected, atol=1e-5, rtol=1e-5
    )
    assert torch.equal(out.dists["F_lag1"], f0)
    assert torch.equal(out.dists["F_lag2"], f1)


def test_a_window_the_initial_condition_does_not_carry_repeats_it() -> None:
    solver, fields = _windowed(
        _Probe(answer=1.0, out_channels=9), "++surrogate.history=2"
    )
    f0 = solver.numeric.tensor(torch.rand(1, 9, 6, 6))

    carrier = fields(F=f0.clone())
    solver.predict(carrier)

    assert torch.equal(carrier.dists["F_lag1"], f0)


def test_the_macroscopic_network_predicts_the_next_density_and_velocity() -> None:
    """Observables in, observables out, from the rest state in units of the problem's
    velocity: a network answering one unit moves the velocity by that velocity and the
    density by its square over the sound speed's, and the window moves back."""
    probe = _Probe(answer=1.0, out_channels=3)
    solver = surrogate_for(
        "testing/minimal",
        "++surrogate.dists=[]",
        "++surrogate.observables=[density,velocity]",
        "++surrogate.output_observables=[density,velocity]",
        "++surrogate.history=2",
        "++surrogate.use_periodic_bc=false",
        "++surrogate.representation.input.kind=physics",
        f"++surrogate.physics_scale={PHYSICS_SCALE}",
        model="block_cnn",
    )
    solver = narrow(solver, SurrogateSolver)
    assert isinstance(solver, BlockCNNSolver)
    solver.register_module("network", probe)
    assert solver.channels == 2 * 3
    numeric = solver.numeric
    rho, rho_old = (1 + numeric.tensor(0.01 * torch.rand(1, 1, 6, 6)) for _ in range(2))
    u, u_old = (numeric.tensor(0.05 * torch.rand(1, 2, 6, 6)) for _ in range(2))
    carrier = solver.make_fields(
        dists={},
        observables={
            "density": rho,
            "density_lag1": rho_old,
            "velocity": u,
            "velocity_lag1": u_old,
            "time_index": 0,
            "dt": 1.0,
            "time": numeric.tensor(0.0),
        },
    )
    sound_speed = _lattice_of(solver).reference_sound_speed
    density_scale = (PHYSICS_SCALE / sound_speed) ** 2

    out = solver.predict(carrier)

    seen = probe.seen
    assert seen is not None
    expected = torch.cat(
        [
            (rho - 1) / density_scale,
            u / PHYSICS_SCALE,
            (rho_old - 1) / density_scale,
            u_old / PHYSICS_SCALE,
        ],
        dim=1,
    )
    torch.testing.assert_close(seen.to(expected.dtype), expected, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(out.observables["density"], rho + density_scale)
    torch.testing.assert_close(out.observables["velocity"], u + PHYSICS_SCALE)
    assert torch.equal(out.observables["density_lag1"], rho)
    assert torch.equal(out.observables["velocity_lag1"], u)


@pytest.mark.parametrize(
    "fields",
    [
        {"observables": ["density"], "output_observables": ["velocity"]},
        {"observables": ["density"], "dists": [], "output_observables": []},
        {"observables": [], "dists": []},
    ],
    ids=["outputs-that-are-not-inputs", "predicts-nothing", "reads-nothing"],
)
def test_a_network_that_predicts_nothing_it_was_given_is_refused_at_compose(
    fields: dict[str, Any],
) -> None:
    config: dict[str, Any] = {
        "type": "block_cnn",
        "hidden_channels": 8,
        "n_dim": 2,
        "channels": 1,
        "dists": ["F"],
    }
    with pytest.raises(ValidationError):
        BlockCNNSurrogateModelConfig(**(config | fields))


@pytest.mark.parametrize(
    ("order", "history", "weights"),
    [(0, 1, (1.0,)), (1, 2, (2.0, -1.0)), (2, 3, (3.0, -3.0, 1.0))],
)
def test_a_network_that_adds_nothing_extrapolates_the_window(
    order: int, history: int, weights: tuple[float, ...]
) -> None:
    """With ``extrapolation_order`` the prediction starts from the window's polynomial
    extrapolation, not from the current frame (backward binomial rule)."""
    solver, fields = _windowed(
        _Probe(answer=0.0, out_channels=9),
        f"++surrogate.history={history}",
        f"++surrogate.extrapolation_order={order}",
    )
    frames = [solver.numeric.tensor(torch.rand(1, 9, 6, 6)) for _ in range(history)]
    window = {"F": frames[0], **{f"F_lag{j}": frames[j] for j in range(1, history)}}

    out = solver.predict(fields(**window))

    expected = sum(w * f for w, f in zip(weights, frames))
    torch.testing.assert_close(out.dists["F"], expected)


def test_an_extrapolation_needs_the_frames_it_extrapolates_from() -> None:
    config: dict[str, Any] = {
        "type": "block_cnn",
        "hidden_channels": 8,
        "n_dim": 2,
        "channels": 18,
        "dists": ["F"],
        "history": 2,
        "extrapolation_order": 2,
    }
    with pytest.raises(ValidationError):
        BlockCNNSurrogateModelConfig(**config)


def test_a_rollout_records_the_state_and_not_the_window_it_carries() -> None:
    """
    A window frame is an input of the next step, not an output: the forecast the rollout
    leaves on the carrier has a time axis for the populations and observables, and none
    for the earlier frames.

    The weights and the populations are random, so they are seeded: an unlucky draw
    leaves the first step non-finite and the rollout stops after one. Other tests on the
    worker leave the default dtype at float64 (the simulate driver sets it for the
    process) and the draws then differ, so the test pins float32.
    """
    with default_dtype(torch.float32):
        torch.manual_seed(0)
        solver = surrogate_for(
            "testing/minimal",
            "++surrogate.dists=[F]",
            "++surrogate.observables=[density,momentum_density,velocity]",
            "++surrogate.history=2",
            "++surrogate.hidden_channels=4",
            "++surrogate.n_layers=1",
            model="block_cnn",
        )
        solver = narrow(solver, SurrogateSolver)
        assert isinstance(solver, BlockCNNSolver)
        numeric = solver.numeric
        f = numeric.tensor(torch.rand(1, 9, 6, 6)) / 9
        rho = numeric.tensor(torch.ones(1, 1, 6, 6))
        flow = numeric.tensor(torch.zeros(1, 2, 6, 6))
        carrier = solver.make_fields(
            dists={"F": f, "F_lag1": f.clone()},
            observables={
                "density": rho,
                "density_lag1": rho.clone(),
                "momentum_density": flow,
                "momentum_density_lag1": flow.clone(),
                "velocity": flow.clone(),
                "velocity_lag1": flow.clone(),
                "time_index": 0,
                "dt": 1.0,
                "time": numeric.tensor(0.0),
            },
        )

        with torch.no_grad():
            solver(carrier, pred_length=2, record_forecast=True)

        assert carrier.dists["F"].shape[2] == 2
        assert carrier.dists["F_lag1"].shape == f.shape
        assert carrier.observables["density_lag1"].shape == rho.shape


def test_the_window_is_declared_by_the_model_but_not_recorded() -> None:
    solver = surrogate_for(
        "testing/minimal",
        "++surrogate.dists=[F]",
        "++surrogate.observables=[density,velocity]",
        "++surrogate.history=2",
        model="block_cnn",
    )
    catalog = solver.field_catalog

    for partition, name in (
        ("dists", "F_lag1"),
        ("observables", "density_lag1"),
        ("observables", "velocity_lag1"),
    ):
        spec = catalog.get(name, partition)
        assert spec is not None
        assert not spec.record
    for partition, name in (("dists", "F"), ("observables", "velocity")):
        spec = catalog.get(name, partition)
        assert spec is not None
        assert spec.record


@pytest.mark.parametrize(
    ("fields", "message"),
    [
        pytest.param({"n_dim": 1}, "convolves 2 spatial axes", id="one-axis"),
        pytest.param({"n_dim": 3}, "convolves 2 spatial axes", id="three-axes"),
        pytest.param({"kernel_size": 4}, "is even", id="even-kernel"),
    ],
)
def test_a_network_the_block_cnn_cannot_build_is_refused_at_compose(
    fields: dict[str, Any], message: str
) -> None:
    arguments: dict[str, Any] = {"n_dim": 2, "kernel_size": 3} | fields
    with pytest.raises(ValidationError, match=message):
        BlockCNNSurrogateModelConfig(
            type="block_cnn",
            hidden_channels=8,
            channels=9,
            dists=["F"],
            **arguments,
        )

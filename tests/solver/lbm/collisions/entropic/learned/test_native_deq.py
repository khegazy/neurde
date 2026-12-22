# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""The native-solver entropy-root DEQ
(`neurde.solver.lbm.collisions.entropic.learned.native_deq`) as `get_model` builds it from a composed
case: where its scale starts, how the solver settings shape the solve and the gradient,
the precision of its map, and the configurations it refuses."""

from __future__ import annotations

import pytest
import torch
from neurde.data.fields_from_model import fields_from_model
from neurde.fields import Fields
from neurde.solver.lbm.collisions.entropic.learned.native_deq import (
    NativeDEQ,
    UpdateMap,
)
from tests.support.assertions import present
from tests.support.fields import (
    lattice_carrier,
    nonequilibrium_carrier,
    predicted_scale,
)
from tests.support.solvers import learned_entropic_overrides, standalone_collision_for
from tests.support.training import backward_gradients

CASE = "testing/minimal_stabilizer"
ALPHA_MIN, ALPHA_MAX = 1.0, 3.0


def small_model(**params: object) -> NativeDEQ:
    torch.manual_seed(0)
    settings = {"hidden_dim": 8, "num_layers": 3, **params}
    model = standalone_collision_for(
        CASE, *learned_entropic_overrides("native_deq", **settings)
    )
    assert isinstance(model, NativeDEQ)
    return model


def test_one_forward_writes_a_finite_scale_inside_the_configured_interval() -> None:
    model = small_model()

    fields, scale = predicted_scale(model)

    assert scale.shape == (1, 1, 4, 4)
    assert torch.isfinite(scale).all()
    assert ALPHA_MIN <= scale.min() <= scale.max() <= ALPHA_MAX
    assert fields.mesoscopic["h_pre"].shape == (1, 1, 4, 4)
    assert fields.mesoscopic["deq_info"]["nstep"].item() <= 18


def test_a_model_trained_on_its_own_may_write_its_report() -> None:
    """The carrier a standalone model gets from its data is built on the table the model
    declares, so a ``train_collision`` step does not stop on an unknown name."""
    model = small_model()
    template = nonequilibrium_carrier()
    fields = fields_from_model(
        model,
        dists={name: template.dists[name] for name in ("F", "Feq")},
        observables={
            name: template.observables[name] for name in ("density", "velocity")
        },
        units="lattice",
    )

    model(fields)

    assert "nstep" in fields.mesoscopic["deq_info"]


@pytest.mark.parametrize("alpha_init", [1.5, 2.0, 2.4])
def test_an_untrained_network_starts_at_alpha_init(alpha_init: float) -> None:
    model = small_model(alpha_init=alpha_init)

    _, scale = predicted_scale(model)

    torch.testing.assert_close(
        scale, torch.full_like(scale, alpha_init), atol=1e-2, rtol=0.0
    )


def test_a_warm_start_far_from_the_fixed_point_solves_to_the_same_scale() -> None:
    model = small_model(alpha_init=1.5)
    fields = nonequilibrium_carrier()
    fields.mesoscopic["entropic_scale"] = torch.full(
        (1, 1, 4, 4), 2.5, dtype=torch.float64
    )

    model(fields)

    torch.testing.assert_close(
        fields.mesoscopic["entropic_scale"],
        torch.full((1, 1, 4, 4), 1.5, dtype=torch.float64),
        atol=1e-2,
        rtol=0.0,
    )


def test_without_a_tolerance_the_iteration_runs_its_whole_budget() -> None:
    model = small_model(solver={"max_iterations": 5, "tol": 0.0})

    fields, _ = predicted_scale(model)

    assert fields.mesoscopic["deq_info"]["nstep"].item() == 5


def test_a_loose_tolerance_stops_the_solve_after_one_step() -> None:
    model = small_model(solver={"max_iterations": 5, "tol": 10.0})

    fields, _ = predicted_scale(model)

    assert fields.mesoscopic["deq_info"]["nstep"].item() == 1


@pytest.mark.parametrize("adjoint", ["broyden", "neumann", "jacobian_free"])
@pytest.mark.parametrize("physics_hint", ["newton", "derivative"])
def test_a_backward_pass_reaches_every_parameter_with_a_finite_gradient(
    adjoint: str, physics_hint: str
) -> None:
    model = small_model(solver={"adjoint": adjoint}, physics_hint=physics_hint)
    reports = []

    def forward() -> torch.Tensor:
        fields = nonequilibrium_carrier()
        model(fields)
        reports.append(fields.mesoscopic["deq_info"])
        return fields.mesoscopic["entropic_scale"]

    gradients = backward_gradients(model, forward)

    reached = [grad for grad in gradients.values() if grad is not None]
    assert gradients
    assert len(reached) == len(gradients)
    assert all(torch.isfinite(present(grad)).all() for grad in reached)
    assert any(grad.abs().sum() > 0 for grad in reached)
    assert "adjoint_nstep" in reports[0]


def test_the_map_runs_in_its_injections_dtype_and_answers_in_the_states() -> None:
    """The encoder's autocast decides the precision of the convolutions: a bf16
    injection runs the (fp32) weights in bf16, and the map's value and its gradient come
    back in the dtype of the state and of the weights."""
    torch.manual_seed(0)
    block = UpdateMap(
        8,
        2,
        dtype=torch.float32,
        device=torch.device("cpu"),
        activation_cls=torch.nn.GELU,
        num_layers=3,
        kernel_size=3,
    )
    for p in block.parameters():
        torch.nn.init.normal_(p, 0.0, 0.2)
    state = torch.randn(1, 1, 6, 6, dtype=torch.float64, requires_grad=True)
    injection = torch.randn(1, 8, 6, 6)
    hints = [torch.randn(1, 1, 6, 6, dtype=torch.float64) for _ in range(3)]

    injected = block.inject(injection)
    exact = block(state, injected, *hints)
    low = block(state, injected.bfloat16(), *hints)
    low.sum().backward()

    assert exact.dtype == low.dtype == torch.float64
    assert state.grad is not None
    assert state.grad.dtype == torch.float64
    assert all(
        p.grad is not None and p.grad.dtype == torch.float32 for p in block.parameters()
    )
    cosine = torch.nn.functional.cosine_similarity(
        exact.flatten(), low.flatten(), dim=0
    )
    assert cosine > 0.99
    assert not torch.equal(exact, low)


def test_the_first_layer_split_over_the_injection_is_the_convolution_of_the_whole() -> (
    None
):
    """``conv([z, tanh(y), hints]) = conv_z(z) + conv_h([tanh(y), hints])``: the map is
    the one the torchdeq model evaluates on the concatenation."""
    torch.manual_seed(0)
    block = UpdateMap(
        8,
        2,
        dtype=torch.float64,
        device=torch.device("cpu"),
        activation_cls=torch.nn.GELU,
        num_layers=3,
        kernel_size=3,
    )
    for p in block.parameters():
        torch.nn.init.normal_(p, 0.0, 0.2)
    state = torch.randn(2, 1, 6, 6, dtype=torch.float64)
    injection = torch.randn(2, 8, 6, 6, dtype=torch.float64)
    hints = [torch.randn(2, 1, 6, 6, dtype=torch.float64) for _ in range(3)]

    whole = block.net(torch.cat([injection, torch.tanh(state), *hints], dim=1))
    split = block(state, block.inject(injection), *hints)

    torch.testing.assert_close(split, whole, atol=1e-12, rtol=0.0)


@pytest.mark.parametrize(
    ("params", "message"),
    [
        ({"alpha_init": 3.5}, "alpha_init must lie strictly inside"),
        ({"alpha_init": 1.0}, "alpha_init must lie strictly inside"),
        ({"encoder_kernel": 2}, "encoder_kernel must be a positive odd int"),
        ({"update_kernel": 4}, "update_kernel must be a positive odd int"),
    ],
    ids=["init-above", "init-on-edge", "even-encoder", "even-update"],
)
def test_an_unbuildable_configuration_is_refused_by_name(
    params: dict[str, object], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        small_model(**params)


def test_a_solver_setting_out_of_range_is_refused() -> None:
    with pytest.raises(ValueError, match="damping"):
        small_model(solver={"damping": 0.0})


def test_a_batch_is_solved_as_each_of_its_samples_is_alone() -> None:
    """Samples converge at different rates and the solver stops evaluating the converged
    ones: the scale each gets, and the steps it takes, are those it gets by itself."""
    model = small_model(
        solver={"max_iterations": 12, "tol": 1e-4, "adjoint": "jacobian_free"}
    )
    torch.manual_seed(1)
    for p in model.parameters():
        torch.nn.init.normal_(p, 0.0, 0.3)
    template = nonequilibrium_carrier()
    feq = template.dists["Feq"]
    ramp = torch.linspace(-1.0, 1.0, feq.numel(), dtype=feq.dtype).view_as(feq)
    amplitudes = (1e-4, 0.05, 0.3, 0.001, 0.01)

    def carrier(amplitude_list: tuple[float, ...]) -> Fields:
        return lattice_carrier(
            {
                "density": template.observables["density"].expand(
                    len(amplitude_list), -1, -1, -1
                ),
                "velocity": template.observables["velocity"].expand(
                    len(amplitude_list), -1, -1, -1
                ),
            },
            {
                "F": torch.cat([feq * (1.0 + a * ramp) for a in amplitude_list]),
                "Feq": feq.expand(len(amplitude_list), -1, -1, -1).clone(),
            },
        )

    together = carrier(amplitudes)
    model(together)
    alone = []
    for a in amplitudes:
        single = carrier((a,))
        model(single)
        alone.append(single)

    steps = together.mesoscopic["deq_info"]["nstep"]
    assert len(set(steps.tolist())) > 1
    torch.testing.assert_close(
        together.mesoscopic["entropic_scale"],
        torch.cat([f.mesoscopic["entropic_scale"] for f in alone]),
        atol=1e-10,
        rtol=0.0,
    )
    assert steps.tolist() == [f.mesoscopic["deq_info"]["nstep"].item() for f in alone]

# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""The learned entropy-root DEQ
(`neurde.solver.lbm.collisions.entropic.learned.entropy_root_deq`) as `get_model` builds it from
a composed case: where its scale starts (``alpha_init``), how the solver flags
(``use_fixed_iter``, ``ift``, tolerance) shape the solve and the gradient, and the
configurations it refuses."""

from __future__ import annotations

import pytest
import torch
from neurde.data.fields_from_model import fields_from_model
from neurde.solver.lbm.collisions.entropic.learned.entropy_root_deq import (
    EntropyRootDEQ,
)
from tests.support.assertions import present
from tests.support.fields import nonequilibrium_carrier, predicted_scale
from tests.support.solvers import learned_entropic_overrides, standalone_collision_for
from tests.support.training import backward_gradients

CASE = "testing/minimal_stabilizer"
ALPHA_MIN, ALPHA_MAX = 1.0, 3.0


def small_model(**params: object) -> EntropyRootDEQ:
    torch.manual_seed(0)
    settings = {"hidden_dim": 8, "num_layers": 3, "deq_max_iterations": 6, **params}
    model = standalone_collision_for(
        CASE, *learned_entropic_overrides("entropy_root_deq", **settings)
    )
    assert isinstance(model, EntropyRootDEQ)
    return model


def test_one_forward_writes_a_finite_scale_inside_the_configured_interval() -> None:
    model = small_model()

    fields, scale = predicted_scale(model)

    assert scale.shape == (1, 1, 4, 4)
    assert torch.isfinite(scale).all()
    assert ALPHA_MIN <= scale.min() <= scale.max() <= ALPHA_MAX
    assert fields.mesoscopic["h_pre"].shape == (1, 1, 4, 4)
    assert fields.mesoscopic["deq_info"]["nstep"].item() <= 6


def test_a_model_trained_on_its_own_may_write_its_report() -> None:
    """The carrier a standalone model gets from its data is built on the table the model
    declares: the pre-collision H and the fixed-point report it writes are in it, so a
    ``train_collision`` step does not stop on an unknown name."""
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

    assert fields.mesoscopic["h_pre"].shape == (1, 1, 4, 4)
    assert "nstep" in fields.mesoscopic["deq_info"]


@pytest.mark.parametrize("alpha_init", [1.5, 2.0, 2.4])
def test_an_untrained_network_starts_at_alpha_init(alpha_init: float) -> None:
    """The head is initialised near zero, so the latent stays at 0 and the scale at
    ``alpha_init``, wherever it sits in the interval."""
    model = small_model(alpha_init=alpha_init)

    _, scale = predicted_scale(model)

    torch.testing.assert_close(
        scale, torch.full_like(scale, alpha_init), atol=1e-2, rtol=0.0
    )


def test_a_warm_start_far_from_the_fixed_point_solves_to_the_same_scale() -> None:
    """The fixed point does not depend on where the solve starts: warm-started at 2.5
    the untrained network still lands on ``alpha_init``."""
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


def test_without_a_tolerance_the_fixed_iteration_runs_its_whole_budget() -> None:
    model = small_model(use_fixed_iter=True, deq_tol=0.0, deq_max_iterations=5)

    fields, _ = predicted_scale(model)

    assert fields.mesoscopic["deq_info"]["nstep"].item() == 5


def test_a_loose_tolerance_stops_the_solve_after_one_step() -> None:
    model = small_model(deq_tol=10.0, deq_max_iterations=5)

    fields, _ = predicted_scale(model)

    assert fields.mesoscopic["deq_info"]["nstep"].item() == 1


@pytest.mark.parametrize("ift", [True, False], ids=["implicit", "unrolled"])
@pytest.mark.parametrize("physics_hint", ["newton", "derivative"])
def test_a_backward_pass_reaches_every_parameter_with_a_finite_gradient(
    ift: bool, physics_hint: str
) -> None:
    model = small_model(ift=ift, physics_hint=physics_hint)

    def forward() -> torch.Tensor:
        fields = nonequilibrium_carrier()
        model(fields)
        return fields.mesoscopic["entropic_scale"]

    gradients = backward_gradients(model, forward)

    assert gradients
    assert all(grad is not None for grad in gradients.values())
    assert all(torch.isfinite(present(grad)).all() for grad in gradients.values())
    assert any(present(grad).abs().sum() > 0 for grad in gradients.values())


@pytest.mark.parametrize(
    ("params", "message"),
    [
        ({"alpha_init": 3.5}, "alpha_init must lie strictly inside"),
        ({"alpha_init": 1.0}, "alpha_init must lie strictly inside"),
        ({"encoder_kernel": 2}, "encoder_kernel must be a positive odd int"),
        ({"update_kernel": 4}, "update_kernel must be a positive odd int"),
        ({"deq_damping": 0.0}, r"damping must be in \(0, 1\]"),
    ],
    ids=["init-above", "init-on-edge", "even-encoder", "even-update", "no-damping"],
)
def test_an_unbuildable_configuration_is_refused_by_name(
    params: dict[str, object], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        small_model(**params)


@pytest.mark.parametrize("damping", [0.1, 0.5, 1.0])
def test_the_step_the_solver_iterates_damps_the_candidate_towards_the_state(
    damping: float,
) -> None:
    """``y' = (1 - λ) y + λ f_θ``: a root of the step is a root of ``f_θ`` for every λ."""
    model = small_model(deq_damping=damping)
    block = model.update_block
    torch.manual_seed(1)
    for p in block.parameters():
        torch.nn.init.normal_(p, 0.0, 0.3)
    state = torch.randn(1, 1, 4, 4, dtype=torch.float64)
    inputs = [torch.randn(1, 8, 4, 4, dtype=torch.float64)] + [
        torch.randn(1, 1, 4, 4, dtype=torch.float64) for _ in range(3)
    ]
    candidate = block.candidate(state, *inputs)

    step = block(state, *inputs)

    torch.testing.assert_close(step, (1.0 - damping) * state + damping * candidate)

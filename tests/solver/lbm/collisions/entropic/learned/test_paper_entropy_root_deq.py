# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""The entropy-root DEQ as the entropic learned closure paper describes it
(`neurde.solver.lbm.collisions.entropic.learned.paper_entropy_root_deq`): the scale is
the DEQ state in ``[1, 3]``, the physics hints are the paper's (Table 4), outside the
graph, and under mixed precision only the encoder is reduced."""

from __future__ import annotations

import pytest
import torch
from neurde.context.precision import PrecisionPolicy
from neurde.kinetic.entropy import entropy_h
from neurde.logging import NeurdeProcessLog
from neurde.solver.lbm.collisions.entropic.learned.entropy_root_core import (
    EntropyProblem,
)
from neurde.solver.lbm.collisions.entropic.learned.paper_entropy_root_deq import (
    INSTABILITY_CAP,
    NEWTON_STEP_LIMIT,
    PaperEntropyRootDEQ,
)
from tests.support.assertions import present
from tests.support.fields import nonequilibrium_carrier, predicted_scale
from tests.support.solvers import learned_entropic_overrides, standalone_collision_for
from tests.support.training import backward_gradients

CASE = "testing/minimal_stabilizer"
ALPHA_MIN, ALPHA_MAX = 1.0, 3.0


def small_model(**params: object) -> PaperEntropyRootDEQ:
    torch.manual_seed(0)
    settings = {"hidden_dim": 8, "num_layers": 3, "deq_max_iterations": 6, **params}
    model = standalone_collision_for(
        CASE, *learned_entropic_overrides("paper_entropy_root_deq", **settings)
    )
    assert isinstance(model, PaperEntropyRootDEQ)
    return model


def test_one_forward_writes_a_finite_scale_inside_the_interval() -> None:
    model = small_model()

    fields, scale = predicted_scale(model)

    assert scale.shape == (1, 1, 4, 4)
    assert torch.isfinite(scale).all()
    assert ALPHA_MIN <= scale.min() <= scale.max() <= ALPHA_MAX
    assert fields.mesoscopic["h_pre"].shape == (1, 1, 4, 4)
    assert fields.mesoscopic["deq_info"]["nstep"].item() <= 6


def test_the_hints_are_the_papers_and_carry_no_graph() -> None:
    """The residual hint is ``sign(G) log(1 + 1e10 |G|)`` of
    ``G = H(f + alpha (f_eq - f)) - H_pre``, the Newton hint is ``tanh(1e3 * step)`` of the
    step clipped to ``[-1, 1]``, and the instability indicator is capped; none of them is
    differentiable in alpha."""
    model = small_model()
    fields = nonequilibrium_carrier()
    problem = EntropyProblem.from_fields(
        fields,
        dist_label="F",
        lattice=model.lattice,
        numeric=model.numeric,
    )
    alpha = torch.full((1, 1, 4, 4), 2.2, dtype=problem.F.dtype, requires_grad=True)

    residual_hint, newton_hint, instability_hint = model.hints(problem, alpha)

    moved = problem.F + alpha.detach() * (problem.F_eq - problem.F)
    residual = entropy_h(moved, problem.weights) - problem.H_pre
    torch.testing.assert_close(
        residual_hint, torch.sign(residual) * torch.log1p(1e10 * residual.abs())
    )
    assert newton_hint.abs().max() <= torch.tanh(torch.tensor(1e3 * NEWTON_STEP_LIMIT))
    assert newton_hint.abs().max() > 0.5
    assert 0.0 <= instability_hint.min() <= instability_hint.max() <= INSTABILITY_CAP
    assert not any(
        h.requires_grad for h in (residual_hint, newton_hint, instability_hint)
    )


def test_the_hint_gains_are_settings() -> None:
    fields = nonequilibrium_carrier()
    hints = {}
    for gains in ({}, {"residual_hint_gain": 1.0, "newton_hint_gain": 1.0}):
        model = small_model(**gains)
        problem = EntropyProblem.from_fields(
            fields,
            dist_label="F",
            lattice=model.lattice,
            numeric=model.numeric,
        )
        alpha = torch.full((1, 1, 4, 4), 2.2, dtype=problem.F.dtype)
        hints[bool(gains)] = model.hints(problem, alpha)

    paper, unit = hints[False], hints[True]
    moved = paper[0].abs().max()
    assert moved > unit[0].abs().max()
    assert paper[1].abs().max() > unit[1].abs().max()
    torch.testing.assert_close(paper[2], unit[2])


def test_mixed_precision_makes_the_network_float32_and_leaves_the_scale_in_the_runs() -> (
    None
):
    model = small_model()
    fields, reference = predicted_scale(model)
    policy = PrecisionPolicy(physics=model.numeric.dtype, autocast=torch.bfloat16)

    taken = model.apply_precision(policy, logger=NeurdeProcessLog.null("test"))
    fields, scale = predicted_scale(model)

    assert taken
    assert {p.dtype for p in model.encoder.parameters()} == {torch.float32}
    assert {p.dtype for p in model.update_block.parameters()} == {torch.float32}
    assert scale.dtype == reference.dtype == model.numeric.dtype
    assert torch.isfinite(scale).all()
    assert ALPHA_MIN <= scale.min() <= scale.max() <= ALPHA_MAX
    assert fields.mesoscopic["h_pre"].dtype == model.numeric.dtype


@pytest.mark.parametrize("ift", [True, False], ids=["implicit", "unrolled"])
def test_a_backward_pass_reaches_every_parameter_with_a_finite_gradient(
    ift: bool,
) -> None:
    model = small_model(ift=ift)

    def forward() -> torch.Tensor:
        fields = nonequilibrium_carrier()
        model(fields)
        return fields.mesoscopic["entropic_scale"]

    gradients = backward_gradients(model, forward)

    reached = [grad for grad in gradients.values() if grad is not None]
    assert reached
    assert len(reached) == len(gradients)
    assert all(torch.isfinite(present(grad)).all() for grad in reached)
    assert any(grad.abs().sum() > 0 for grad in reached)


@pytest.mark.parametrize(
    ("params", "message"),
    [
        ({"hidden_dim": 12}, "multiple of 8"),
        ({"num_layers": 2}, "greater than or equal to 3"),
        ({"alpha_init": 3.5}, "alpha_init must lie strictly inside"),
    ],
    ids=["hidden-not-multiple", "too-shallow", "init-above"],
)
def test_an_unbuildable_configuration_is_refused_by_name(
    params: dict[str, object], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        small_model(**params)

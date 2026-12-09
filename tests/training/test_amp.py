# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Mixed precision (AMP) against full precision: the policy a run's precision resolves to
(`neurde/training/amp.py`, `neurde/context/precision.py`) and the models'
``apply_precision``.

These do not claim bit-equality under bf16 autocast. They guard against gross
breakage: finite outputs, α in bounds, and an AMP forward staying close to the same
float32 weights run without autocast. Autocast to bf16 needs a CUDA device.
"""

from __future__ import annotations

import logging
from pathlib import Path

import pytest
import torch
from neurde.config.components.precision import PrecisionConfig
from neurde.context.precision import PrecisionPolicy
from neurde.equilibrium_closures.learned.equilibrium import LearnedEquilibrium
from neurde.fields import Fields
from neurde.logging import NeurdeProcessLog
from neurde.simulation.access import solver_of
from neurde.solver.lbm.collisions.common.base_stabilizer import LearnedStabilizer
from neurde.solver.lbm.collisions.entropic.learned.mlp import MLP
from neurde.solver.lbm.solver import LBMSolver
from neurde.training.amp import apply_precision_to_model, resolve_precision
from tests.support.assertions import narrow, present
from tests.support.lbm import lbm_solver
from tests.support.solvers import (
    learned_closure_for,
    learned_stabilizer_for,
    learned_stabilizer_overrides,
    solver_for,
)
from tests.support.training import trainer_for

DEVICE = torch.device("cuda")
SCOPES = [
    pytest.param("learned_closure", "train_closure", id="learned_closure"),
    pytest.param("solver", "train_solver", id="solver"),
    pytest.param("stabilizer", "train_collision", id="stabilizer"),
]
STABILIZER_CASE = "testing/minimal_stabilizer"
MLP_STABILIZER = ("precision.dtype=float32",)
DEQ_STABILIZER = (
    "precision.dtype=float32",
    *learned_stabilizer_overrides("entropy_root_deq"),
)


LOGGER = NeurdeProcessLog.null("neurde.tests")


def mixed(model: LearnedStabilizer | LearnedEquilibrium) -> PrecisionPolicy:
    return PrecisionPolicy(physics=model.numeric.dtype, autocast=torch.bfloat16)


def _with_amp[M: LearnedStabilizer | LearnedEquilibrium](model: M) -> M:
    model.apply_precision(mixed(model), logger=LOGGER)
    return model


def _stabilizer_fields(
    model: LearnedStabilizer, *, dtype: torch.dtype, seed: int
) -> Fields:
    """Physics-like float64 inputs of the solver path, a float32 network under AMP."""
    torch.manual_seed(seed)
    b, h, w, q = 1, 8, 8, model.lattice.Q
    dists = {
        "F": torch.randn(b, q, h, w, device=DEVICE, dtype=dtype).abs() + 0.1,
        "Feq": torch.randn(b, q, h, w, device=DEVICE, dtype=dtype).abs() + 0.1,
    }
    observables = {
        "density": torch.ones(b, 1, h, w, device=DEVICE, dtype=dtype),
        "velocity": torch.zeros(b, 2, h, w, device=DEVICE, dtype=dtype),
    }
    return Fields.build(
        catalog=None,
        dists=dists,
        mesoscopic={},
        observables=observables,
        units="lattice",
        normalization_type="none",
    )


@pytest.mark.gpu
@pytest.mark.parametrize(
    "overrides",
    [
        pytest.param(MLP_STABILIZER, id="mlp"),
        pytest.param(DEQ_STABILIZER, id="entropy_root_deq"),
        pytest.param(
            (
                "precision.dtype=float32",
                *learned_stabilizer_overrides("paper_entropy_root_deq"),
            ),
            id="paper_entropy_root_deq",
        ),
        pytest.param(
            ("precision.dtype=float32", *learned_stabilizer_overrides("native_deq")),
            id="native_deq",
        ),
    ],
)
def test_stabilizer_amp_forward_is_close_to_the_float32_reference(
    overrides: tuple[str, ...],
) -> None:
    """Same float32 weights: AMP bf16 autocast against a pure float32 forward."""
    reference = learned_stabilizer_for(STABILIZER_CASE, *overrides).to(DEVICE)
    amp_model = learned_stabilizer_for(STABILIZER_CASE, *overrides).to(DEVICE)
    amp_model.load_state_dict(reference.state_dict())
    _with_amp(amp_model)

    with torch.no_grad():
        fields_ref = _stabilizer_fields(reference, dtype=torch.float64, seed=7)
        fields_amp = _stabilizer_fields(reference, dtype=torch.float64, seed=7)
        reference(fields_ref)
        amp_model(fields_amp)

    a_ref = fields_ref.mesoscopic["stability_scale"]
    a_amp = fields_amp.mesoscopic["stability_scale"]
    assert torch.isfinite(a_ref).all()
    assert torch.isfinite(a_amp).all()
    assert a_amp.min() >= 1.0 - 1e-4
    assert a_amp.max() <= 3.0 + 1e-4
    torch.testing.assert_close(a_amp.float(), a_ref.float(), rtol=5e-2, atol=5e-2)


@pytest.mark.gpu
@pytest.mark.parametrize(
    "overrides",
    [
        pytest.param(DEQ_STABILIZER, id="entropy_root_deq"),
        pytest.param(
            (
                "precision.dtype=float32",
                *learned_stabilizer_overrides("paper_entropy_root_deq"),
            ),
            id="paper_entropy_root_deq",
        ),
    ],
)
def test_under_mixed_precision_the_encoder_alone_runs_in_the_reduced_dtype(
    overrides: tuple[str, ...],
) -> None:
    """The paper's precision: the encoder's convolutions in bfloat16, the update block's
    in float32."""
    model = _with_amp(learned_stabilizer_for(STABILIZER_CASE, *overrides).to(DEVICE))
    seen: dict[str, set[torch.dtype]] = {"encoder": set(), "update_block": set()}
    for name, dtypes in seen.items():
        for layer in getattr(model, name).modules():
            if isinstance(layer, torch.nn.Conv2d):
                layer.register_forward_hook(
                    lambda _m, _i, out, dtypes=dtypes: dtypes.add(out.dtype)
                )

    with torch.no_grad():
        model(_stabilizer_fields(model, dtype=torch.float64, seed=3))

    assert seen == {
        "encoder": {torch.bfloat16},
        "update_block": {torch.float32},
    }


@pytest.mark.gpu
def test_learned_closure_amp_keeps_the_equilibrium_close_to_the_float64_renormalization() -> (
    None
):
    """AMP on the method must not wreck the exponential renormalization, which stays in
    float64."""
    reference = learned_closure_for("testing/minimal", population="F").to(DEVICE)
    amp_model = narrow(
        learned_closure_for("testing/minimal", population="F").to(DEVICE),
        LearnedEquilibrium,
    )
    amp_model.load_state_dict(reference.state_dict())
    _with_amp(amp_model)
    b, h, w = 1, 8, 8
    observables = {
        "density": torch.ones(b, 1, h, w, device=DEVICE, dtype=torch.float64),
        "velocity": torch.zeros(b, 2, h, w, device=DEVICE, dtype=torch.float64),
        "temperature": torch.ones(b, 1, h, w, device=DEVICE, dtype=torch.float64),
    }

    def fields() -> Fields:
        return Fields.build(
            catalog=None,
            dists={},
            mesoscopic={},
            observables=dict(observables),
            units="lattice",
            normalization_type="none",
        )

    fields_ref, fields_amp = fields(), fields()
    with torch.no_grad():
        reference.equilibrium(fields_ref)
        amp_model.equilibrium(fields_amp)

    eq_ref, eq_amp = fields_ref.dists["Feq"], fields_amp.dists["Feq"]
    assert eq_ref.dtype == torch.float64
    assert eq_amp.dtype == torch.float64
    assert torch.isfinite(eq_amp).all()
    torch.testing.assert_close(eq_amp, eq_ref, rtol=5e-2, atol=5e-2)


@pytest.mark.gpu
def test_stabilizer_amp_backward_gives_finite_gradients() -> None:
    model = _with_amp(learned_stabilizer_for(STABILIZER_CASE).to(DEVICE))
    fields = _stabilizer_fields(model, dtype=torch.float64, seed=11)
    target = torch.full((1, 1, 8, 8), 2.0, device=DEVICE, dtype=torch.float32)

    model(fields)
    loss = torch.mean((fields.mesoscopic["stability_scale"] - target) ** 2)
    loss.backward()

    grads = [p.grad for p in model.parameters() if p.requires_grad]
    assert grads
    assert all(g is not None and bool(torch.isfinite(g).all()) for g in grads)


def precision(dtype: str = "float64", **fields: object) -> PrecisionConfig:
    return PrecisionConfig.model_validate({"dtype": dtype, **fields})


@pytest.mark.gpu
@pytest.mark.parametrize(("model_type", "task"), SCOPES)
def test_the_policy_is_armed_on_cuda_for_every_scope(
    model_type: str, task: str, caplog: pytest.LogCaptureFixture
) -> None:
    """Every scope arms bf16 autocast on CUDA, with no grad scaler (bf16 needs none)."""
    with caplog.at_level(logging.INFO):
        policy = resolve_precision(
            precision(amp_enabled=True, amp_dtype="bf16"),
            model_type=model_type,
            device=DEVICE,
            logger=NeurdeProcessLog("neurde.tests.amp"),
        )

    assert policy == PrecisionPolicy(physics=torch.float64, autocast=torch.bfloat16)
    assert not policy.needs_grad_scaler
    assert any(model_type in message for message in caplog.messages)


@pytest.mark.parametrize(("model_type", "task"), SCOPES)
def test_the_policy_is_declined_with_a_warning_off_cuda(
    model_type: str, task: str, caplog: pytest.LogCaptureFixture
) -> None:
    """On the CPU the request is declined, and the log says why."""
    with caplog.at_level(logging.WARNING):
        policy = resolve_precision(
            precision(amp_enabled=True),
            model_type=model_type,
            device=torch.device("cpu"),
            logger=NeurdeProcessLog("neurde.tests.amp"),
        )

    assert not policy.mixed
    assert any("CUDA unavailable" in message for message in caplog.messages)


def test_a_run_that_does_not_ask_for_amp_gets_the_native_policy(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Not asking is not a request that was declined: nothing is logged."""
    with caplog.at_level(logging.INFO):
        policy = resolve_precision(
            precision("float32"),
            model_type="stabilizer",
            device=torch.device("cpu"),
            logger=NeurdeProcessLog("neurde.tests.amp"),
        )

    assert not caplog.messages

    assert policy == PrecisionPolicy(physics=torch.float32)
    assert policy.network == torch.float32


def test_a_model_that_is_no_learned_network_is_refused_with_its_name(
    caplog: pytest.LogCaptureFixture,
) -> None:
    with caplog.at_level(logging.WARNING):
        resolve_precision(
            precision(amp_enabled=True),
            model_type="forecast",
            device=DEVICE,
            logger=NeurdeProcessLog("neurde.tests.amp"),
        )

    assert any("model_type='forecast'" in message for message in caplog.messages)


def test_the_network_runs_in_float32_under_mixed_precision_and_in_the_physics_otherwise() -> (
    None
):
    assert PrecisionPolicy(physics=torch.float64).network == torch.float64
    mixed_policy = PrecisionPolicy(physics=torch.float64, autocast=torch.float16)
    assert mixed_policy.network == torch.float32
    assert mixed_policy.needs_grad_scaler
    assert not PrecisionPolicy(
        physics=torch.float64, autocast=torch.bfloat16
    ).needs_grad_scaler


def test_an_autocast_that_is_not_a_reduced_dtype_is_refused() -> None:
    with pytest.raises(ValueError, match="autocast must be bfloat16 or float16"):
        PrecisionPolicy(physics=torch.float64, autocast=torch.float32)


def test_the_autocast_region_is_a_no_op_off_cuda() -> None:
    policy = PrecisionPolicy(physics=torch.float64, autocast=torch.bfloat16)
    x = torch.randn(4, 4, dtype=torch.float32)

    with policy.autocast_context(torch.device("cpu")):
        assert (x @ x).dtype == torch.float32


def test_casting_a_models_weights_does_not_change_its_precision() -> None:
    model = learned_stabilizer_for(STABILIZER_CASE, "precision.dtype=float64")

    model.to(dtype=torch.float32)

    assert model.numeric is model.context.numeric
    assert model.numeric.dtype == torch.float64


def test_a_stabilizer_model_takes_the_policy_and_keeps_its_physics_ends_in_float64() -> (
    None
):
    """The network is cast to float32 for autocast; the front end and the chart are the
    physics side of the model and stay in the carrier's dtype, so a scale fitted in
    float64 is not rounded to float32."""
    model = narrow(
        learned_stabilizer_for(STABILIZER_CASE, "precision.dtype=float64"), MLP
    )
    assert next(model.parameters()).dtype == torch.float64

    applied = apply_precision_to_model(
        model, mixed(model), model_type="stabilizer", logger=LOGGER
    )

    assert applied
    assert model.numeric.dtype == torch.float64
    assert model.precision == mixed(model)
    assert model.mlp_model.parameters().__next__().dtype == torch.float32
    assert model.front_end.center.dtype == torch.float64
    assert model.front_end.scale.dtype == torch.float64
    assert model.chart.scale.dtype == torch.float64


def test_applying_the_same_policy_twice_is_a_no_op(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """The trainer applies the policy before compile and again before its optimizer."""
    model = learned_stabilizer_for(STABILIZER_CASE, "precision.dtype=float64")
    model.apply_precision(mixed(model), logger=LOGGER)

    with caplog.at_level(logging.INFO):
        applied = model.apply_precision(
            mixed(model), logger=NeurdeProcessLog("neurde.tests.amp")
        )

    assert applied
    assert not caplog.messages


def test_a_model_without_a_scoped_autocast_keeps_its_dtype_and_says_so(
    caplog: pytest.LogCaptureFixture,
) -> None:
    model = learned_stabilizer_for(STABILIZER_CASE, "precision.dtype=float64")
    type(model).supports_autocast = False
    try:
        with caplog.at_level(logging.WARNING):
            applied = model.apply_precision(
                mixed(model), logger=NeurdeProcessLog("neurde.tests.amp")
            )
    finally:
        type(model).supports_autocast = True

    assert not applied
    assert next(model.parameters()).dtype == torch.float64
    assert not model.precision.mixed
    assert any("not supported" in message for message in caplog.messages)


def test_a_policy_for_another_physics_dtype_is_refused() -> None:
    model = learned_stabilizer_for(STABILIZER_CASE, "precision.dtype=float64")

    with pytest.raises(ValueError, match="physics dtype"):
        model.apply_precision(
            PrecisionPolicy(physics=torch.float32, autocast=torch.bfloat16),
            logger=LOGGER,
        )


def test_the_native_policy_leaves_a_model_alone() -> None:
    model = learned_stabilizer_for(STABILIZER_CASE, "precision.dtype=float64")

    applied = apply_precision_to_model(
        model,
        PrecisionPolicy(physics=torch.float64),
        model_type="stabilizer",
        logger=LOGGER,
    )

    assert not applied
    assert next(model.parameters()).dtype == torch.float64


def test_policy_skips_a_numeric_stabilizer_silently(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A solver whose stabilizer is numeric has nothing to cast, and says nothing of it
    being unsupported."""
    solver = solver_for("testing/minimal_weakly")
    assert not isinstance(
        present(lbm_solver(solver).collision).stabilizer, LearnedStabilizer
    )

    with caplog.at_level(logging.INFO):
        applied = apply_precision_to_model(
            solver,
            PrecisionPolicy(physics=torch.float64, autocast=torch.bfloat16),
            model_type="solver",
            logger=NeurdeProcessLog("neurde.tests.amp"),
        )

    assert applied is False
    assert not any("not supported" in message for message in caplog.messages)


def test_a_stabilizer_run_on_another_model_is_skipped_and_the_policy_is_not_applied(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A learned equilibrium is a learned component, but not a stabilizer."""
    model = narrow(
        learned_closure_for(
            "testing/minimal", "precision.dtype=float64", population="F"
        ),
        LearnedEquilibrium,
    )

    with caplog.at_level(logging.WARNING):
        applied = apply_precision_to_model(
            model,
            mixed(model),
            model_type="stabilizer",
            logger=NeurdeProcessLog("neurde.tests.amp"),
        )

    assert applied is False
    assert not model.precision.mixed
    assert next(model.parameters()).dtype == torch.float64
    assert any("not a stabilizer" in message for message in caplog.messages)


def test_the_policy_casts_the_learned_equilibria_of_a_solver(tmp_path: Path) -> None:
    """The learned closures of a solver are the ones cast."""
    _, model = trainer_for("testing/minimal", task="train_solver", tmp_path=tmp_path)

    applied = apply_precision_to_model(
        model,
        PrecisionPolicy(
            physics=narrow(solver_of(model), LBMSolver).numeric.dtype,
            autocast=torch.bfloat16,
        ),
        model_type="solver",
        logger=LOGGER,
    )

    assert applied is True


@pytest.mark.gpu
@pytest.mark.parametrize("scope", ["stabilizer", "learned_closure"])
def test_the_policy_applied_after_loading_weights_casts_the_network(scope: str) -> None:
    """The eval path loads float64 weights, then arms AMP: the network is cast to
    float32 and its scoped autocast is on."""
    if scope == "stabilizer":
        model = learned_stabilizer_for(STABILIZER_CASE, "precision.dtype=float64").to(
            DEVICE
        )
    else:
        model = narrow(
            learned_closure_for(
                "testing/minimal", "precision.dtype=float64", population="F"
            ).to(DEVICE),
            LearnedEquilibrium,
        )
    assert next(model.parameters()).dtype == torch.float64

    apply_precision_to_model(model, mixed(model), model_type=scope, logger=LOGGER)

    assert model.precision.mixed
    assert next(model.parameters()).dtype == torch.float32

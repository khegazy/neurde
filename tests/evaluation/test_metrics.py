# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""Loss and evaluation metrics: `neurde/evaluation/metrics/`."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pytest
import torch
from hypothesis import assume, given
from neurde.config.components.metric_terms import (
    LossTerm,
    ThermoSecondLawParams,
    WeightedMseParams,
    parse_loss_map,
)
from neurde.data.sample import PhysicsBuckets
from neurde.evaluation import Metrics
from omegaconf import OmegaConf
from tests.support import strategies as st_k
from tests.support.apps import REPO_ROOT
from tests.support.metrics import shell_band_energy
from tests.support.training import flat_sample


def _loss(raw: dict) -> dict[str, LossTerm]:
    parsed = parse_loss_map(raw)
    assert parsed is not None
    return parsed


def _relative_kinetic_energy_reference(pred, target, n_spatial_dims):
    from neurde.utils.tensor import dtype_eps

    pred_speed_sq = torch.sum(pred * pred, dim=1)
    target_speed_sq = torch.sum(target * target, dim=1)
    spatial_dims = tuple(range(pred_speed_sq.ndim - n_spatial_dims, pred_speed_sq.ndim))
    pred_energy = 0.5 * torch.mean(pred_speed_sq, dim=spatial_dims)
    target_energy = 0.5 * torch.mean(target_speed_sq, dim=spatial_dims)
    return torch.mean(
        (pred_energy - target_energy) ** 2
        / (target_energy**2 + dtype_eps(target_energy))
    )


@pytest.mark.parametrize(
    ("shape", "n_spatial_dims"),
    [
        ((2, 2, 3, 8, 8), 2),
        ((2, 3, 5, 6, 7), 3),
    ],
)
def test_relative_kinetic_energy_matches_reference(shape, n_spatial_dims):
    target = torch.linspace(0.1, 1.0, steps=math.prod(shape))
    target = target.reshape(shape)
    pred = 0.9 * target

    metrics = Metrics(
        _loss(
            {
                "relative_kinetic_energy": {
                    "observables": ["velocity"],
                    "scale": 1.0,
                }
            }
        ),
        N_spatial_dims=n_spatial_dims,
        is_temporal=len(shape) == n_spatial_dims + 3,
        device=torch.device("cpu"),
    )

    total, results = metrics(flat_sample({"velocity": pred}, {"velocity": target}))

    expected = _relative_kinetic_energy_reference(pred, target, n_spatial_dims)
    assert total.item() == pytest.approx(expected.item())
    assert results["relative_kinetic_energy-velocity"].item() == pytest.approx(
        expected.item()
    )


@pytest.mark.parametrize(
    ("shape", "n_spatial_dims"),
    [
        ((2, 2, 3, 8, 8), 2),
        ((2, 3, 4, 6, 6, 6), 3),
    ],
)
def test_shell_band_energy_full_band_matches_kinetic_energy(shape, n_spatial_dims):
    torch.manual_seed(2)
    field = torch.randn(*shape, dtype=torch.float64)
    metrics = Metrics(
        _loss({"relative_kinetic_energy": {"observables": ["velocity"]}}),
        N_spatial_dims=n_spatial_dims,
        is_temporal=True,
        device=torch.device("cpu"),
    )

    shell_energy = shell_band_energy(metrics, field, include_zero=True)

    field_flat = torch.movedim(field, 1, -n_spatial_dims - 1).reshape(
        -1,
        shape[1],
        *shape[-n_spatial_dims:],
    )
    reference_energy = 0.5 * torch.mean(
        torch.sum(field_flat * field_flat, dim=1),
        dim=tuple(range(1, 1 + n_spatial_dims)),
    )

    torch.testing.assert_close(shell_energy, reference_energy)


@pytest.mark.parametrize(
    ("shape", "n_spatial_dims"),
    [
        ((2, 2, 3, 8, 8), 2),
        ((2, 3, 4, 6, 6, 6), 3),
    ],
)
def test_shell_energy_low_k_matches_scaled_energy_ratio(shape, n_spatial_dims):
    torch.manual_seed(0)
    target = torch.randn(*shape)
    pred = 0.9 * target
    metrics = Metrics(
        _loss(
            {
                "shell_energy_low_k": {
                    "observables": ["velocity"],
                    "params": {"max_shell": 3},
                }
            }
        ),
        N_spatial_dims=n_spatial_dims,
        is_temporal=True,
        device=torch.device("cpu"),
    )

    total, _ = metrics(flat_sample({"velocity": pred}, {"velocity": target}))

    expected = (0.9**2 - 1.0) ** 2
    assert total.item() == pytest.approx(expected, rel=1e-5)


@pytest.mark.parametrize(
    ("shape", "n_spatial_dims"),
    [
        ((2, 2, 3, 8, 8), 2),
        ((2, 3, 4, 6, 6, 6), 3),
    ],
)
def test_shell_energy_high_k_excess_only_penalizes_excess(shape, n_spatial_dims):
    torch.manual_seed(1)
    target = torch.randn(*shape)
    metrics = Metrics(
        _loss(
            {
                "shell_energy_high_k_excess": {
                    "observables": ["velocity"],
                    "params": {"min_shell": 3},
                }
            }
        ),
        N_spatial_dims=n_spatial_dims,
        is_temporal=True,
        device=torch.device("cpu"),
    )

    below_target, _ = metrics(
        flat_sample({"velocity": 0.5 * target}, {"velocity": target})
    )
    above_target, _ = metrics(
        flat_sample({"velocity": 1.5 * target}, {"velocity": target})
    )

    assert below_target.item() == pytest.approx(0.0, abs=1e-12)
    assert above_target.item() > 0.0


@pytest.mark.parametrize("term", ["spectral_error", "relative_spectral_error"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_a_spectral_loss_has_a_finite_gradient_where_a_mode_is_exactly_zero(
    term, dtype
):
    """A constant field has no content in any mode but the mean, so most of its spectrum
    is exactly 0; the modulus there must not turn the gradient into NaN."""
    shape = (1, 1, 2, 8, 8)
    target = torch.ones(shape, dtype=dtype)
    pred = torch.ones(shape, dtype=dtype, requires_grad=True)
    metrics = Metrics(
        _loss({term: {"observables": ["density"], "scale": 1.0}}),
        N_spatial_dims=2,
        is_temporal=True,
        device=torch.device("cpu"),
    )

    total, _ = metrics(flat_sample({"density": pred}, {"density": target}))
    total.backward()

    assert pred.grad is not None
    assert torch.isfinite(pred.grad).all()


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_a_spectral_loss_runs_in_the_precision_of_its_field_not_the_default(dtype):
    """The transform matrices are built in the field's precision, so a float32 field is
    scored the same whatever the process's default dtype is."""
    other = torch.float64 if dtype == torch.float32 else torch.float32
    shape = (1, 1, 2, 8, 8)
    pred = torch.linspace(0.0, 1.0, math.prod(shape), dtype=dtype).reshape(shape)
    target = torch.flip(pred, dims=(-1,))
    metrics = Metrics(
        _loss({"spectral_error": {"observables": ["density"], "scale": 1.0}}),
        N_spatial_dims=2,
        is_temporal=True,
        device=torch.device("cpu"),
    )
    previous = torch.get_default_dtype()
    torch.set_default_dtype(other)
    try:
        total, _ = metrics(flat_sample({"density": pred}, {"density": target}))
    finally:
        torch.set_default_dtype(previous)

    assert torch.isfinite(total)


def test_observables_all_expands_to_all_keys_at_call_time():
    """``observables: all`` expands to all keys common to preds and targets."""
    pred = torch.zeros(2, 1, 4, 8, 8)
    target = torch.ones(2, 1, 4, 8, 8)
    pred_v = torch.zeros(2, 2, 4, 8, 8)
    target_v = torch.ones(2, 2, 4, 8, 8)

    metrics = Metrics(
        _loss({"mse": {"observables": "all", "scale": 1.0}}),
        N_spatial_dims=2,
        is_temporal=True,
        device=torch.device("cpu"),
    )

    total, results = metrics(
        flat_sample(
            {"density": pred, "velocity": pred_v},
            {"density": target, "velocity": target_v},
        )
    )

    assert "mse-density" in results
    assert "mse-velocity" in results
    assert total.item() == pytest.approx(2.0)


def test_mse_masked_distribution_tensor_broadcasts_over_lattice_dim():
    """Gmageq-like [B,C,T,Q,Nx,Ny] with spatial bulk_mask [1,1,1,Nx,Ny]."""
    pred = torch.randn(2, 2, 1, 9, 8, 8)
    target = pred + 0.1 * torch.randn_like(pred)
    mask = torch.ones(1, 1, 1, 8, 8, dtype=torch.bool)
    mask[:, :, :, :2, :] = False

    metrics = Metrics(
        _loss({"mse": {"observables": ["Gmageq"], "scale": 1.0}}),
        N_spatial_dims=2,
        is_temporal=True,
        device=torch.device("cpu"),
    )

    total, results = metrics(
        flat_sample({"Gmageq": pred}, {"Gmageq": target}),
        mask=mask,
    )

    expected = torch.mean((pred[:, :, :, :, 2:, :] - target[:, :, :, :, 2:, :]) ** 2)
    assert total.item() == pytest.approx(expected.item())
    assert results["mse-Gmageq"].item() == pytest.approx(expected.item())


def test_jac_reg_is_the_value_of_the_probe_a_forward_left_beside_the_predictions():
    """The probe is scratch on the prediction, not a tensor of it: the loss calls it,
    and a backward pass through the loss reaches what the probe differentiates."""
    density = torch.ones(4, 1)
    weight = torch.tensor(0.5, requires_grad=True)
    metrics = Metrics(
        _loss({"jac_reg": {"scale": 2.0, "observables": "all"}}),
        N_spatial_dims=2,
        is_temporal=False,
        device=torch.device("cpu"),
    )
    sample = flat_sample(
        {"density": density},
        {"density": density},
        scratch={"deq_info": {"jacobian": lambda: weight.square()}},
    )

    total, _ = metrics(sample)
    total.backward()

    assert float(total) == pytest.approx(0.5)
    assert weight.grad is not None
    assert float(weight.grad) == pytest.approx(2.0)


@pytest.mark.parametrize("scratch", [{}, {"deq_info": {"nstep": 3}}])
def test_jac_reg_of_a_model_that_left_no_probe_is_refused(scratch: dict):
    metrics = Metrics(
        _loss({"jac_reg": {"scale": 1.0, "observables": "all"}}),
        N_spatial_dims=2,
        is_temporal=False,
        device=torch.device("cpu"),
    )
    density = torch.ones(4, 1)

    with pytest.raises(KeyError, match="Jacobian probe"):
        metrics(
            flat_sample({"density": density}, {"density": density}, scratch=scratch)
        )


def test_a_term_is_scored_on_the_steps_its_cadence_selects():
    """The cadence is on every loss term: training scores it every ``every_n_steps``
    from step 0, validation only when ``on_validation``, and ``enabled: false`` turns it
    off in both."""
    cadence = {
        "scale": 0.1,
        "observables": "all",
        "every_n_steps": 100,
        "on_validation": False,
    }

    def metrics_of(**overrides: object) -> Metrics:
        return Metrics(
            _loss({"mse": {**cadence, **overrides}}),
            N_spatial_dims=2,
            is_temporal=False,
            device=torch.device("cpu"),
        )

    metrics = metrics_of()
    assert metrics.is_active("mse", 0)
    assert metrics.is_active("mse", 100)
    assert not metrics.is_active("mse", 50)
    assert metrics.is_active("mse")
    assert not metrics.is_active("mse", 100, for_training=False)
    assert metrics_of(on_validation=True).is_active("mse", 50, for_training=False)
    disabled = metrics_of(enabled=False)
    assert not disabled.is_active("mse", 100)
    assert not disabled.is_active("mse", 100, for_training=False)


def test_a_term_off_its_cadence_is_not_evaluated():
    density = torch.ones(4, 1)
    metrics = Metrics(
        _loss({"mse": {"scale": 1.0, "observables": "all", "every_n_steps": 10}}),
        N_spatial_dims=2,
        is_temporal=False,
        device=torch.device("cpu"),
    )
    sample = flat_sample({"density": density}, {"density": 2.0 * density})

    on, _ = metrics(sample, global_step=10)
    off, results = metrics(sample, global_step=11)

    assert float(on) == pytest.approx(1.0)
    assert float(off) == 0.0
    assert "mse-density" not in results


@pytest.mark.property
@given(
    term=st_k.metric_terms(),
    field=st_k.signed_tensor((2, 2, 3, 8, 8)),
)
def test_every_metric_is_zero_on_identical_prediction_and_target(
    term: tuple[str, dict], field: torch.Tensor
) -> None:
    assume(float(field.abs().max()) > 1e-2)
    name, params = term
    metrics = Metrics(
        _loss({name: {"observables": ["velocity"], **params}}),
        N_spatial_dims=2,
        is_temporal=True,
        device=torch.device("cpu"),
    )

    total, _ = metrics(flat_sample({"velocity": field}, {"velocity": field}))

    assert total.item() == pytest.approx(0.0, abs=1e-9)


@pytest.mark.parametrize(
    ("field_shape", "mask_shape", "is_temporal"),
    [
        ((2, 9, 8, 8), (2, 1, 8, 8), False),
        ((2, 9, 1, 8, 8), (1, 1, 1, 8, 8), True),
    ],
    ids=["fluid-mask-on-a-snapshot", "bulk-mask-on-a-rollout"],
)
def test_mse_with_a_mask_averages_over_the_masked_cells_only(
    field_shape: tuple[int, ...], mask_shape: tuple[int, ...], is_temporal: bool
) -> None:
    """A mask over the spatial cells (one channel) broadcasts over the lattice channels;
    a loss that ignored it would average the solid cells in too."""
    generator = torch.Generator().manual_seed(0)
    pred = torch.randn(field_shape, generator=generator)
    target = torch.randn(field_shape, generator=generator)
    mask = torch.ones(mask_shape, dtype=torch.bool)
    mask[..., 3:5, 3:5] = False
    metrics = Metrics(
        _loss({"mse": {"observables": ["Geq"], "scale": 1.0}}),
        N_spatial_dims=2,
        is_temporal=is_temporal,
        device=torch.device("cpu"),
    )

    total, results = metrics(flat_sample({"Geq": pred}, {"Geq": target}), mask=mask)

    expected = ((pred - target) ** 2)[mask.expand_as(pred)].mean()
    unmasked = torch.mean((pred - target) ** 2)
    assert results["mse-Geq"].item() == pytest.approx(expected.item())
    assert total.item() == pytest.approx(expected.item())
    assert expected.item() != pytest.approx(unmasked.item())


def _relative_l2_term(is_temporal: bool) -> Metrics:
    return Metrics(
        _loss({"relative_l2": {"observables": ["Geq"], "scale": 1.0}}),
        N_spatial_dims=2,
        is_temporal=is_temporal,
        device=torch.device("cpu"),
    )


@pytest.mark.parametrize(
    ("shape", "is_temporal"),
    [((3, 9, 8, 8), False), ((3, 9, 4, 8, 8), True)],
    ids=["snapshot", "rollout"],
)
def test_relative_l2_is_the_mean_over_samples_and_steps_of_the_error_over_the_target(
    shape: tuple[int, ...], is_temporal: bool
) -> None:
    """One norm per sample, and per step of a rollout, over every channel and cell: a
    step whose target is large does not hide the error of one whose target is small."""
    generator = torch.Generator().manual_seed(0)
    target = torch.randn(shape, generator=generator)
    if is_temporal:
        target *= torch.tensor([1.0, 10.0, 100.0, 1000.0]).view(1, 1, 4, 1, 1)
    pred = target + torch.randn(shape, generator=generator)
    sample = flat_sample({"Geq": pred}, {"Geq": target})

    total, results = _relative_l2_term(is_temporal)(sample)

    pairs = (
        [(pred[b, :, t], target[b, :, t]) for b in range(3) for t in range(4)]
        if is_temporal
        else [(pred[b], target[b]) for b in range(3)]
    )
    expected = torch.stack([(p - t).norm() / t.norm() for p, t in pairs]).mean()
    whole = (pred - target).norm() / target.norm()
    assert results["relative_l2-Geq"].item() == pytest.approx(expected.item())
    assert total.item() == pytest.approx(expected.item())
    assert expected.item() != pytest.approx(whole.item())


@pytest.mark.parametrize(
    ("field_shape", "mask_shape", "is_temporal"),
    [
        ((2, 9, 8, 8), (2, 1, 8, 8), False),
        ((2, 9, 3, 8, 8), (1, 1, 1, 8, 8), True),
    ],
    ids=["fluid-mask-on-a-snapshot", "bulk-mask-on-a-rollout"],
)
def test_relative_l2_with_a_mask_norms_the_masked_cells_only(
    field_shape: tuple[int, ...], mask_shape: tuple[int, ...], is_temporal: bool
) -> None:
    generator = torch.Generator().manual_seed(0)
    pred = torch.randn(field_shape, generator=generator)
    target = torch.randn(field_shape, generator=generator)
    mask = torch.ones(mask_shape, dtype=torch.bool)
    mask[..., 3:5, 3:5] = False
    kept = mask.expand_as(pred)

    _, results = _relative_l2_term(is_temporal)(
        flat_sample({"Geq": pred}, {"Geq": target}), mask=mask
    )

    ratios = []
    for b in range(field_shape[0]):
        for t in range(field_shape[2]) if is_temporal else [None]:
            index = (b, slice(None), t) if is_temporal else (b,)
            keep = kept[index]
            ratios.append(
                (pred[index][keep] - target[index][keep]).norm()
                / target[index][keep].norm()
            )
    assert results["relative_l2-Geq"].item() == pytest.approx(
        torch.stack(ratios).mean().item()
    )


def test_relative_l2_has_a_zero_gradient_where_the_prediction_is_exact() -> None:
    """The norm is not differentiable at zero: a perfect step must not turn the loss
    into NaN."""
    target = torch.rand((2, 9, 3, 6, 6)) + 0.5
    pred = target.clone().requires_grad_()

    total, _ = _relative_l2_term(True)(flat_sample({"Geq": pred}, {"Geq": target}))
    total.backward()

    assert pred.grad is not None
    assert torch.isfinite(pred.grad).all()


def _second_law_inputs(
    steps: int, recorded: tuple[int, ...] | None = None
) -> tuple[Any, dict, dict]:
    """
    A solver, the predictions of *steps* recorded steps (per-step ``F``,
    ``F_collided``, ``temperature`` and ``time_index``) and the batch (``F``,
    ``temperature`` and ``time_index`` 0).

    *recorded* is the step of each recorded frame, consecutive from 1 by default.

    The collision of a step is an arbitrary map of the populations before it, so that
    the term cannot rebuild it from anything but ``F_collided``. The temperature differs
    from step to step, and the lattice weights depend on it.
    """
    from tests.support.solvers import solver_for

    model = solver_for("testing/minimal_compressible")
    generator = torch.Generator().manual_seed(0)

    def uniform(*shape: int) -> torch.Tensor:
        return torch.rand(*shape, generator=generator, dtype=torch.float64)

    # Each collision raises the entropy in some cells and lowers it in others.
    batch_F = 0.5 + uniform(1, 9, 4, 4)
    F = 0.5 + uniform(1, 9, steps, 4, 4)
    before = torch.cat([batch_F.unsqueeze(2), F[:, :, :-1]], dim=2)
    pred = {
        "F": F,
        "F_collided": before * (1.0 + 0.4 * (uniform(1, 9, steps, 4, 4) - 0.5)),
        "temperature": 0.3 + 0.1 * uniform(1, 1, steps, 1, 1),
        "time_index": torch.tensor(recorded or range(1, steps + 1)).reshape(1, 1, -1),
    }
    batch = {
        "F": batch_F,
        "temperature": 0.3 + 0.1 * uniform(1, 1, 1, 1),
        "time_index": torch.zeros(1, 1),
    }
    return model, pred, batch


def _expected_second_law(pred: dict, batch: dict, model: Any, scored: list[int]) -> Any:
    """The mean over the collisions of the *scored* frames of the mean rise of the
    entropy of the cells that rise, each from its own state before and temperature."""
    from neurde.kinetic.entropy import boltzmann_h
    from neurde.simulation.access import lattice_of

    lattice = lattice_of(model)
    losses = []
    for t in scored:
        pre = batch["F"] if t == 0 else pred["F"][:, :, t - 1]
        T = batch["temperature"] if t == 0 else pred["temperature"][:, :, t - 1]
        rise = torch.relu(
            boltzmann_h(pred["F_collided"][:, :, t], lattice, T)
            - boltzmann_h(pre, lattice, T)
        )
        losses.append(rise.sum() / ((rise > 0).sum() + 1e-10))
    return torch.stack(losses).mean()


def _second_law(pred: dict, batch: dict, model: Any) -> Any:
    metrics = Metrics(
        _loss({"thermo_second_law": {"scale": 1.0, "observables": ["all"]}}),
        N_spatial_dims=2,
        is_temporal=True,
        device=torch.device("cpu"),
    )
    return metrics.thermo_second_law(
        pred, batch=batch, model=model, params=ThermoSecondLawParams()
    )


@pytest.mark.parametrize("steps", [1, 3])
def test_thermo_second_law_scores_the_collision_of_every_step_of_the_forecast(steps):
    """
    The forecast holds the collision of every step, ``F_collided``.

    Its populations before the collision are the batch's for the first step and those of
    the step before for the others, and the temperature is that of the same state. The
    term is the mean over the steps of the mean rise of the entropy of the cells that
    rise. The lattice weights depend on the temperature.
    """
    from neurde.simulation.access import lattice_of

    model, pred, batch = _second_law_inputs(steps)
    assert not lattice_of(model).use_static_weights
    expected = _expected_second_law(pred, batch, model, list(range(steps)))

    assert expected > 0
    torch.testing.assert_close(
        _second_law(pred, batch, model), expected, rtol=1e-9, atol=0.0
    )


def test_thermo_second_law_scores_only_the_collisions_whose_state_before_is_recorded():
    """
    A forecast of spaced steps holds the collision of step ``t`` beside the state of an
    earlier step.

    The entropy of the two differs by the flow, which is not a collision,
    so the term leaves those collisions out: here the frames at steps 4 and 5, 8 and 9
    follow frames at steps 3 and 7 and the first frame follows the batch.
    """
    model, pred, batch = _second_law_inputs(5, recorded=(1, 3, 4, 7, 8))
    expected = _expected_second_law(pred, batch, model, [0, 2, 4])

    assert expected > 0
    torch.testing.assert_close(
        _second_law(pred, batch, model), expected, rtol=1e-9, atol=0.0
    )


def test_thermo_second_law_of_a_spaced_forecast_of_a_real_solver_is_the_true_term():
    """
    A BGK collision does not raise the entropy, so the term of a forecast is 0 whatever
    steps the forecast records.

    Pairing a collision with the recorded state of an earlier step instead reads the
    change of the entropy by the flow.
    """
    from neurde.initialization.loader import run_initialize
    from neurde.kinetic.entropy import boltzmann_h
    from neurde.simulation.access import kinetic_solver_of, lattice_of
    from tests.support.cases import compose_case
    from tests.support.solvers import build_solver, solver_default_dtype

    run_cfg = compose_case(
        "testing/minimal_weakly", ["case.discretization.spatial.grid=[16,16]"]
    )
    solver, discretization = build_solver(run_cfg)
    with torch.no_grad(), solver_default_dtype(solver):
        initial = run_initialize(kinetic_solver_of(solver), run_cfg, discretization)
        state = solver(
            initial.fields,
            population_corrector=initial.population_corrector,
            pred_length=2,
            save_results=False,
        )
        batch = {
            "F": state.dists["F"].clone(),
            "temperature": state.observables["temperature"].clone(),
            "time_index": torch.tensor(state.observables["time_index"]).reshape(1, 1),
        }
        forecast = solver(
            state,
            pred_length=6,
            save_results=False,
            record_forecast=True,
            record_forecast_steps=[2, 4, 6],
        )
    pred = {**forecast.dists.tensors(), **forecast.observables.tensors()}
    lattice = lattice_of(solver)
    pre = pred["F"][:, :, 0]
    flow = torch.relu(
        boltzmann_h(pred["F_collided"][:, :, 1], lattice, pred["temperature"][:, :, 0])
        - boltzmann_h(pre, lattice, pred["temperature"][:, :, 0])
    ).max()

    assert pred["time_index"].flatten().tolist() == [4, 6, 8]
    assert flow > 1e-5
    assert _second_law(pred, batch, solver) < 1e-12


def test_thermo_second_law_of_a_forecast_with_no_consecutive_steps_is_zero():
    model, pred, batch = _second_law_inputs(3, recorded=(2, 5, 9))

    assert _second_law(pred, batch, model) == 0


@pytest.mark.parametrize(
    "term",
    [
        "thermo_second_law",
        "second_law_equality",
        "penalize_stability_scale",
    ],
)
def test_a_whole_state_term_refuses_every_observable_one_at_a_time(term: str) -> None:
    """``observables: all`` expands to one field per call, and these terms read the
    populations and the stabilizer's scale of the whole prediction: the loss presets
    that spelled it so could not train a solver."""
    with pytest.raises(ValueError, match=r"list \[all\]"):
        Metrics(
            _loss({term: {"scale": 1.0, "observables": "all"}}),
            N_spatial_dims=2,
            is_temporal=True,
            device=torch.device("cpu"),
        )


LOSS_PRESETS = sorted((REPO_ROOT / "configs" / "loss").glob("*.yaml"))


@pytest.mark.parametrize("preset", LOSS_PRESETS, ids=lambda path: path.stem)
def test_every_loss_preset_builds_its_metrics(preset) -> None:
    raw = OmegaConf.to_container(OmegaConf.load(preset), resolve=True)
    assert isinstance(raw, dict)

    metrics = Metrics(
        parse_loss_map(raw),
        N_spatial_dims=2,
        is_temporal=True,
        device=torch.device("cpu"),
    )

    assert set(metrics.metric_names) == set(raw)


def _shell_energy_spectrum(field: np.ndarray, dims: int) -> np.ndarray:
    """Energy per integer shell 1..N/2 of a ``(*grid)`` field by NumPy's FFT: the shell
    of a mode is its wave vector's length rounded to an integer."""
    grid = field.shape[-dims:]
    energy = 0.5 * np.abs(np.fft.fftn(field)) ** 2 / np.prod(grid) ** 2
    k = np.meshgrid(*[np.fft.fftfreq(n, d=1.0 / n) for n in grid], indexing="ij")
    shell = np.rint(np.sqrt(sum(component**2 for component in k))).astype(int)
    return np.array([energy[shell == s].sum() for s in range(1, min(grid) // 2 + 1)])


def _relative_spectral(
    metrics: Metrics, pred: torch.Tensor, target: torch.Tensor
) -> float:
    total, _ = metrics(flat_sample({"density": pred}, {"density": target}))
    return float(total)


def _relative_spectral_metrics(dims: int) -> Metrics:
    return Metrics(
        _loss({"relative_spectral_error": {"observables": ["density"], "scale": 1.0}}),
        N_spatial_dims=dims,
        is_temporal=True,
        device=torch.device("cpu"),
    )


@pytest.mark.parametrize(("dims", "grid"), [(2, (16, 12)), (3, (8, 8, 6))])
def test_relative_spectral_error_is_the_log_ratio_of_the_shell_energy_spectra(
    dims: int, grid: tuple[int, ...]
) -> None:
    generator = torch.Generator().manual_seed(3)
    shape = (1, 1, 1, *grid)
    pred = torch.randn(shape, generator=generator, dtype=torch.float64)
    target = torch.randn(shape, generator=generator, dtype=torch.float64)

    got = _relative_spectral(_relative_spectral_metrics(dims), pred, target)

    pred_spectrum = _shell_energy_spectrum(pred[0, 0, 0].numpy(), dims)
    target_spectrum = _shell_energy_spectrum(target[0, 0, 0].numpy(), dims)
    want = np.mean((np.log(pred_spectrum) - np.log(target_spectrum)) ** 2)
    assert got == pytest.approx(want, rel=1e-10)


def test_a_multiple_of_the_field_scores_the_squared_log_of_its_energy_ratio() -> None:
    target = torch.randn(1, 1, 1, 16, 16, generator=torch.Generator().manual_seed(1))

    got = _relative_spectral(_relative_spectral_metrics(2), 2.0 * target, target)

    assert got == pytest.approx(math.log(4.0) ** 2, rel=1e-4)


def test_relative_spectral_error_sees_the_spectrum_and_not_the_realization() -> None:
    """A wave and the same wave turned a quarter (wave vector (3, 0) to (0, 3)) share a
    shell, so their spectra agree and the error is zero; the mode-by-mode error is
    not."""
    n = 16
    x = torch.arange(n, dtype=torch.float64) * 2.0 * math.pi / n
    along_x = torch.cos(3.0 * x).reshape(1, 1, 1, n, 1).expand(1, 1, 1, n, n)
    along_y = torch.cos(3.0 * x).reshape(1, 1, 1, 1, n).expand(1, 1, 1, n, n)
    shifted = torch.roll(along_x, shifts=2, dims=-2)
    metrics = _relative_spectral_metrics(2)

    assert _relative_spectral(metrics, along_y, along_x) == pytest.approx(
        0.0, abs=1e-12
    )
    assert _relative_spectral(metrics, shifted, along_x) == pytest.approx(
        0.0, abs=1e-12
    )
    per_mode = Metrics(
        _loss({"spectral_error": {"observables": ["density"], "scale": 1.0}}),
        N_spatial_dims=2,
        is_temporal=True,
        device=torch.device("cpu"),
    )
    assert _relative_spectral(per_mode, along_y, along_x) > 1.0


def test_a_monitor_term_is_reported_and_left_out_of_the_total() -> None:
    """A recipe watches the spread of the stability scale beside the loss it trains."""
    metrics = Metrics(
        _loss(
            {
                "mse": {"observables": ["velocity"], "scale": 2.0},
                "std": {
                    "observables": ["velocity"],
                    "scale": 1.0,
                    "monitor_only": True,
                },
            }
        ),
        N_spatial_dims=2,
        is_temporal=False,
        device=torch.device("cpu"),
    )
    target = torch.zeros(2, 2, 4, 4)
    pred = torch.arange(64.0).reshape(2, 2, 4, 4)

    total, results = metrics(flat_sample({"velocity": pred}, {"velocity": target}))

    assert total.item() == pytest.approx(2.0 * pred.pow(2).mean().item())
    assert results["std-velocity"].item() == pytest.approx(pred.std().item())


def _spectral_error(pred: torch.Tensor, target: torch.Tensor, dims: int) -> float:
    metrics = Metrics(
        _loss({"spectral_error": {"observables": ["density"], "scale": 1.0}}),
        N_spatial_dims=dims,
        is_temporal=True,
        device=torch.device("cpu"),
    )
    total, _ = metrics(flat_sample({"density": pred}, {"density": target}))
    return total.item()


@pytest.mark.parametrize(("dims", "grid"), [(2, (16, 12)), (2, (9, 8)), (3, (8, 6, 5))])
def test_spectral_error_is_the_mean_squared_log_ratio_of_the_mode_magnitudes(
    dims: int, grid: tuple[int, ...]
) -> None:
    """Every mode of the grid counts once, on odd and even sides alike (a transform that
    listed the Nyquist mode of an even side twice weighed it double)."""
    generator = torch.Generator().manual_seed(5)
    shape = (1, 1, 2, *grid)
    pred = torch.randn(shape, generator=generator, dtype=torch.float64)
    target = torch.randn(shape, generator=generator, dtype=torch.float64)

    axes = tuple(range(-dims, 0))

    def magnitude(x: torch.Tensor) -> np.ndarray:
        return np.abs(np.fft.fftn(x.numpy(), axes=axes)) / np.sqrt(np.prod(grid))

    eps = np.finfo(np.float64).eps
    want = np.mean(
        (np.log(magnitude(pred) + eps) - np.log(magnitude(target) + eps)) ** 2
    )

    assert _spectral_error(pred, target, dims) == pytest.approx(want, rel=1e-10)


def test_spectral_error_does_not_see_a_translation() -> None:
    """The magnitude of a mode is unchanged by shifting the field."""
    target = torch.randn(1, 1, 1, 16, 16, generator=torch.Generator().manual_seed(2))
    shifted = torch.roll(target, shifts=(3, 5), dims=(-2, -1))

    assert _spectral_error(shifted, target, 2) == pytest.approx(0.0, abs=1e-8)
    assert _spectral_error(2.0 * target, target, 2) == pytest.approx(
        math.log(2.0) ** 2, rel=1e-4
    )


def _weighted_mse(
    pred: torch.Tensor, target: torch.Tensor, **params: Any
) -> torch.Tensor:
    metrics = Metrics(None, 2, False, torch.device("cpu"))
    return metrics.weighted_mse(pred, target, params=WeightedMseParams(**params))


def test_the_papers_weighted_mse_is_the_plain_mean_of_the_weighted_squared_residual() -> (
    None
):
    """``mean((1 + w |delta_target|) (delta_pred - delta_target)^2)``, no normalization."""
    torch.manual_seed(0)
    target = 2.0 + 1.0e-3 * torch.randn(3, 1, 4, 4, dtype=torch.float64)
    pred = 2.0 + 1.0e-3 * torch.randn(3, 1, 4, 4, dtype=torch.float64)

    loss = _weighted_mse(pred, target, w_non_bgk=1.0e5, normalize_by_target_rms=False)

    delta = target - 2.0
    expected = ((1.0 + 1.0e5 * delta.abs()) * (pred - target) ** 2).mean()
    torch.testing.assert_close(loss, expected)


def test_normalizing_by_the_target_rms_makes_the_loss_independent_of_the_output_scale() -> (
    None
):
    torch.manual_seed(1)
    target = torch.randn(3, 1, 4, 4, dtype=torch.float64)
    pred = torch.randn(3, 1, 4, 4, dtype=torch.float64)

    def loss(factor: float, *, normalize: bool) -> torch.Tensor:
        return _weighted_mse(
            2.0 + factor * pred,
            2.0 + factor * target,
            w_non_bgk=0.0,
            normalize_by_target_rms=normalize,
        )

    torch.testing.assert_close(loss(1.0, normalize=True), loss(10.0, normalize=True))
    torch.testing.assert_close(
        loss(10.0, normalize=False), 100.0 * loss(1.0, normalize=False)
    )
    # Each sample's error over its own target RMS: the loss of one sample is the
    # mean of its squared error over its target's mean square.
    per_sample = ((pred - target) ** 2).mean(dim=(1, 2, 3)) / (target**2).mean(
        dim=(1, 2, 3)
    )
    torch.testing.assert_close(loss(1.0, normalize=True), per_sample.mean())


def _total_variation_diminishing(
    pred: torch.Tensor, target: torch.Tensor, n_spatial_dims: int = 2
) -> torch.Tensor:
    metrics = Metrics(
        _loss(
            {"total_variation_diminishing": {"observables": ["velocity"], "scale": 1.0}}
        ),
        N_spatial_dims=n_spatial_dims,
        is_temporal=True,
        device=torch.device("cpu"),
    )
    total, _ = metrics(flat_sample({"velocity": pred}, {"velocity": target}))
    return total


def _steps_of_a_rollout(amplitudes: list[float]) -> torch.Tensor:
    """``(1, 1, T, 16, 16)``: a wave whose amplitude at each step is given."""
    x = torch.linspace(0, 6.28, 16, dtype=torch.float64)
    wave = torch.sin(x)[:, None] * torch.ones(1, 16, dtype=torch.float64)
    return (torch.tensor(amplitudes, dtype=torch.float64)[:, None, None] * wave)[
        None, None
    ]


def test_total_variation_diminishing_charges_a_rise_of_the_total_variation_only() -> (
    None
):
    growing = _steps_of_a_rollout([1.0, 2.0, 3.0])
    shrinking = _steps_of_a_rollout([3.0, 2.0, 1.0])

    assert _total_variation_diminishing(growing, growing) > 1e-4
    assert _total_variation_diminishing(shrinking, shrinking) == 0.0


def _total_variation_reference(field: np.ndarray) -> np.ndarray:
    """
    The interior mean of the summed central differences of each step.

    ``field`` is ``(T, *grid)``. Each central difference is cut to the interior.
    """
    interior = (slice(None), *(slice(1, -1),) * (field.ndim - 1))
    gradients = [
        np.abs(np.gradient(field, axis=a))[interior] for a in range(1, field.ndim)
    ]
    return sum(gradients).reshape(field.shape[0], -1).mean(axis=1)


@pytest.mark.parametrize("grid", [(9,), (5, 6), (5, 6, 7)], ids=["1d", "2d", "3d"])
def test_total_variation_diminishing_follows_the_central_differences_in_any_dimension(
    grid: tuple[int, ...],
) -> None:
    """A random field of unequal axes: a mixed-up axis or trim moves the value."""
    rng = np.random.default_rng(7)
    field = rng.standard_normal((4, *grid))
    variation = _total_variation_reference(field)
    expected = np.maximum(variation[1:] - variation[:-1], 0.0) ** 2

    got = _total_variation_diminishing(
        torch.from_numpy(field)[None, None],
        torch.zeros(1, 1, *field.shape, dtype=torch.float64),
        len(grid),
    )

    assert expected.max() > 0
    assert float(got) == pytest.approx(expected.mean(), rel=1e-10)


@pytest.mark.parametrize("grid", [(9,), (5, 6), (5, 6, 7)], ids=["1d", "2d", "3d"])
def test_total_variation_diminishing_passes_a_smoothed_field_and_charges_a_sharpened_one(
    grid: tuple[int, ...],
) -> None:
    rng = np.random.default_rng(3)
    rough = rng.standard_normal(grid)
    mean = rough.mean()
    smooth = mean + 0.5 * (rough - mean)
    target = torch.zeros(1, 1, 2, *grid, dtype=torch.float64)

    def score(first: np.ndarray, second: np.ndarray) -> float:
        pred = torch.from_numpy(np.stack([first, second]))[None, None]
        return float(_total_variation_diminishing(pred, target, len(grid)))

    assert score(rough, smooth) == 0.0
    assert score(smooth, rough) > 1e-4


def test_total_variation_diminishing_reads_the_prediction_and_not_the_target() -> None:
    growing = _steps_of_a_rollout([1.0, 2.0, 3.0])

    assert torch.equal(
        _total_variation_diminishing(growing, growing),
        _total_variation_diminishing(growing, torch.randn_like(growing)),
    )


def test_a_rollout_of_one_step_has_no_total_variation_to_diminish() -> None:
    one_step = _steps_of_a_rollout([5.0])

    assert _total_variation_diminishing(one_step, one_step) == 0.0


def _spaced_total_variation(
    states: torch.Tensor,
    previous: dict[str, torch.Tensor],
    *,
    weight: float = 1.0,
    mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """The term of the states ``(B, 1, S, 16, 16)`` as a spaced block scores them: one
    step each, the batch axis running over the samples and then their states."""
    metrics = Metrics(
        _loss(
            {"total_variation_diminishing": {"observables": ["velocity"], "scale": 1.0}}
        ),
        N_spatial_dims=2,
        is_temporal=True,
        device=torch.device("cpu"),
    )
    merged = states.transpose(1, 2).flatten(end_dim=1).unsqueeze(2)
    buckets = PhysicsBuckets(dists={}, mesoscopic={}, observables={"velocity": merged})
    return metrics.total_variation_between_states(
        buckets,
        buckets,
        previous,
        n_samples=len(states),
        mask=mask,
        global_step=None,
        weight=weight,
    )


def _growing_and_shrinking_samples() -> torch.Tensor:
    return torch.cat(
        [_steps_of_a_rollout([1.0, 2.0, 4.0]), _steps_of_a_rollout([3.0, 1.0, 2.0])]
    )


def test_states_scored_one_step_each_have_the_total_variation_of_their_rollout() -> (
    None
):
    states = _growing_and_shrinking_samples()

    spaced = _spaced_total_variation(states, {})

    assert spaced > 1e-4
    torch.testing.assert_close(spaced, _total_variation_diminishing(states, states))


def test_a_chunk_is_compared_with_the_last_state_of_the_chunk_before() -> None:
    states = _growing_and_shrinking_samples()
    previous: dict[str, torch.Tensor] = {}

    # A block of three states in chunks of two and one: each pair is charged once, in
    # the chunk its later state is in, at the weight that keeps the average of the
    # chunks equal to the mean over the block's two pairs.
    first = _spaced_total_variation(states[:, :, :2], previous, weight=2 * 1 / 2)
    second = _spaced_total_variation(states[:, :, 2:], previous, weight=2 * 1 / 2)

    torch.testing.assert_close(
        (first + second) / 2, _total_variation_diminishing(states, states)
    )
    torch.testing.assert_close(previous["velocity"], states[:, :, 2:])
    assert _spaced_total_variation(states[:, :, 2:], {}) == 0.0


def test_the_spaced_total_variation_keeps_the_gradient_inside_its_chunk() -> None:
    states = _growing_and_shrinking_samples().requires_grad_()
    previous: dict[str, torch.Tensor] = {}
    _spaced_total_variation(states[:, :, :1], previous)

    _spaced_total_variation(states[:, :, 1:], previous).backward()

    assert states.grad is not None
    assert states.grad[:, :, 1:].abs().max() > 0
    assert states.grad[:, :, :1].abs().max() == 0


def test_the_spaced_total_variation_sees_only_the_fluid_a_stencil_stays_in() -> None:
    states = _growing_and_shrinking_samples()
    fluid = torch.ones(1, 1, 1, 16, 16, dtype=torch.bool)
    fluid[..., :, :4] = False

    masked = _spaced_total_variation(states, {}, mask=fluid)

    metrics = Metrics(
        _loss(
            {"total_variation_diminishing": {"observables": ["velocity"], "scale": 1.0}}
        ),
        N_spatial_dims=2,
        is_temporal=True,
        device=torch.device("cpu"),
    )
    dense, _ = metrics(
        flat_sample({"velocity": states}, {"velocity": states}), mask=fluid
    )
    torch.testing.assert_close(masked, dense)
    assert masked != _spaced_total_variation(states, {})


def test_the_spaced_total_variation_refuses_a_mask_that_moves_in_time() -> None:
    with pytest.raises(NotImplementedError, match="moves in time"):
        _spaced_total_variation(
            _growing_and_shrinking_samples(),
            {},
            mask=torch.ones(1, 1, 3, 16, 16, dtype=torch.bool),
        )


def test_total_variation_diminishing_pushes_a_growing_prediction_down() -> None:
    pred = _steps_of_a_rollout([1.0, 2.0, 3.0]).requires_grad_()

    _total_variation_diminishing(pred, pred.detach()).backward()

    assert pred.grad is not None
    assert pred.grad[0, 0, 2].abs().max() > 0
    assert torch.isfinite(pred.grad).all()

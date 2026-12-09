# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""The second-law terms (`neurde/evaluation/metrics/thermodynamic.py`) on the prediction of
a stabilizer: it holds ``F`` and the scale, and ``Feq`` only where the batch does."""

from __future__ import annotations

import pytest
import torch
from neurde.config.components.metric_terms import (
    EmptyParams,
    SecondLawEqualityParams,
    ThermoSecondLawParams,
    parse_loss_map,
)
from neurde.evaluation import Metrics
from neurde.simulation.access import lattice_of
from neurde.utils.tensor import dtype_eps
from tests.support.solvers import solver_for

TEMPERATURE = 1.0 / 3.0
ALL_TERMS = {"observables": ["all"], "scale": 1.0}


def _metrics() -> Metrics:
    loss = parse_loss_map(
        {
            "second_law_equality": ALL_TERMS,
            "penalize_stability_scale": ALL_TERMS,
            "thermo_second_law": ALL_TERMS,
        }
    )
    assert loss is not None
    return Metrics(
        loss, N_spatial_dims=2, is_temporal=False, device=torch.device("cpu")
    )


def _stabilizer_sample() -> tuple[dict, dict, torch.Tensor]:
    """A stabilizer prediction (``F`` echoed, no ``Feq``), its batch, the lattice
    weights."""
    model = solver_for("testing/minimal_stabilizer")
    weights = lattice_of(model).static_weights.to(torch.float64).view(1, 9, 1, 1)
    generator = torch.Generator().manual_seed(0)
    F = 0.5 + torch.rand(1, 9, 4, 4, generator=generator, dtype=torch.float64)
    Feq = F * (1.0 + 0.4 * (torch.rand(1, 9, 4, 4, generator=generator) - 0.5))
    scale = 1.5 + torch.rand(1, 1, 4, 4, generator=generator, dtype=torch.float64)
    temperature = torch.full((1, 1, 1, 1), TEMPERATURE, dtype=torch.float64)
    pred = {"F": F, "stability_scale": scale, "temperature": temperature}
    batch = {"F": F, "Feq": Feq.to(torch.float64), "temperature": temperature}
    return pred, batch, weights


def _h(populations: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    return (populations * torch.log(populations / weights)).sum(dim=1)


def test_the_mirror_entropy_of_a_stabilizer_prediction_reads_feq_from_the_batch() -> (
    None
):
    pred, batch, weights = _stabilizer_sample()
    model = solver_for("testing/minimal_stabilizer")
    F, Feq, scale = batch["F"], batch["Feq"], pred["stability_scale"]

    got = _metrics().second_law_equality(
        pred,
        batch=batch,
        model=model,
        params=SecondLawEqualityParams(loss_type="l1"),
    )

    expected = (_h(F - scale * (F - Feq), weights) - _h(F, weights)).abs().mean()
    assert expected > 0
    torch.testing.assert_close(got, expected, rtol=1e-9, atol=0.0)


def test_the_mirror_entropy_reads_the_same_feq_from_the_prediction_or_the_batch() -> (
    None
):
    pred, batch, _ = _stabilizer_sample()
    model = solver_for("testing/minimal_stabilizer")
    params = SecondLawEqualityParams(loss_type="l1")

    from_batch = _metrics().second_law_equality(
        pred, batch=batch, model=model, params=params
    )
    from_pred = _metrics().second_law_equality(
        {**pred, "Feq": batch["Feq"]}, batch={}, model=model, params=params
    )

    torch.testing.assert_close(from_pred, from_batch, rtol=0.0, atol=0.0)


def test_the_scale_regularizer_of_a_stabilizer_prediction_reads_feq_from_the_batch() -> (
    None
):
    pred, batch, weights = _stabilizer_sample()
    model = solver_for("testing/minimal_stabilizer")
    F, Feq, scale = batch["F"], batch["Feq"], pred["stability_scale"]

    got = _metrics().penalize_stability_scale(
        pred, {}, batch=batch, model=model, params=EmptyParams()
    )

    gap = (_h(F, weights) - _h(Feq, weights)).abs()
    expected = ((2 - scale).square() / (gap + dtype_eps(gap))).mean()
    torch.testing.assert_close(got, expected, rtol=1e-9, atol=0.0)


def _assert_names_the_keys(message: str, term: str) -> None:
    assert term in message
    assert "'Feq'" in message
    assert "['F', 'stability_scale', 'temperature']" in message
    assert "['F', 'temperature']" in message


def test_the_mirror_entropy_that_finds_no_feq_names_the_keys_it_looked_in() -> None:
    pred, batch, _ = _stabilizer_sample()
    del batch["Feq"]

    with pytest.raises(KeyError) as raised:
        _metrics().second_law_equality(
            pred,
            batch=batch,
            model=solver_for("testing/minimal_stabilizer"),
            params=SecondLawEqualityParams(),
        )

    _assert_names_the_keys(raised.value.args[0], "second_law_equality")


def test_the_scale_regularizer_that_finds_no_feq_names_the_keys_it_looked_in() -> None:
    pred, batch, _ = _stabilizer_sample()
    del batch["Feq"]

    with pytest.raises(KeyError) as raised:
        _metrics().penalize_stability_scale(
            pred,
            {},
            batch=batch,
            model=solver_for("testing/minimal_stabilizer"),
            params=EmptyParams(),
        )

    _assert_names_the_keys(raised.value.args[0], "penalize_stability_scale")


def test_the_h_theorem_refuses_a_stabilizer_prediction_and_names_its_keys() -> None:
    pred, batch, _ = _stabilizer_sample()
    model = solver_for("testing/minimal_stabilizer")

    with pytest.raises(KeyError) as raised:
        _metrics().thermo_second_law(
            pred, batch=batch, model=model, params=ThermoSecondLawParams()
        )

    message = raised.value.args[0]
    assert "F_collided" in message
    assert "['F', 'stability_scale', 'temperature']" in message

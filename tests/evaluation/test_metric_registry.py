# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""The registry of metric terms: `neurde/config/components/metric_terms.py`."""

from __future__ import annotations

import subprocess
import sys
from collections.abc import Iterator

import pytest
import torch
from neurde.config.components.metric_terms import (
    METRIC_TERM_REGISTRY,
    EmptyParams,
    HuberParams,
    MetricParams,
    SecondLawEqualityParams,
    ShellBandParams,
    ThermoSecondLawParams,
    WeightedMseParams,
    metric_term_registration,
    parse_eval_map,
    parse_loss_map,
    parse_params_for_metric,
    register_metric_term,
)
from neurde.evaluation import Metrics
from pydantic import ValidationError
from tests.support.assertions import narrow, present
from tests.support.training import flat_sample

BUILT_IN_PARAMS: dict[str, type[MetricParams]] = {
    "huber_loss": HuberParams,
    "weighted_mse": WeightedMseParams,
    "shell_energy_low_k": ShellBandParams,
    "shell_energy_mid_k": ShellBandParams,
    "shell_energy_high_k": ShellBandParams,
    "shell_energy_high_k_excess": ShellBandParams,
    "thermo_second_law": ThermoSecondLawParams,
    "second_law_equality": SecondLawEqualityParams,
}
BUILT_IN_WITHOUT_PARAMS = [
    "l1",
    "mean",
    "std",
    "min",
    "max",
    "mean_squared",
    "mse",
    "relative_mse",
    "relative_l2",
    "total_variation_diminishing",
    "relative_kinetic_energy",
    "spectral_error",
    "relative_spectral_error",
    "jac_reg",
    "penalize_stability_scale",
]
FIRST_SHELL = {
    "shell_energy_low_k": 1,
    "shell_energy_mid_k": 12,
    "shell_energy_high_k": 22,
    "shell_energy_high_k_excess": 24,
}


class ScaledMeanParams(MetricParams):
    """The params of a plugin term: a factor on the mean."""

    factor: float = 2.0


def scaled_mean(
    metrics: Metrics,
    pred: torch.Tensor,
    target: torch.Tensor,
    batch: object = None,
    model: object = None,
    *,
    params: ScaledMeanParams,
) -> torch.Tensor:
    """A plugin kernel: ``factor`` times the mean of the prediction."""
    del metrics, target, batch, model
    return params.factor * pred.mean()


@pytest.fixture
def scaled_mean_term() -> Iterator[None]:
    register_metric_term(
        "scaled_mean_for_test", params=ScaledMeanParams, defaults={"factor": 5.0}
    )(scaled_mean)
    yield
    del METRIC_TERM_REGISTRY["scaled_mean_for_test"]


def _metrics(raw: dict) -> Metrics:
    return Metrics(
        present(parse_loss_map(raw)),
        N_spatial_dims=2,
        is_temporal=True,
        device=torch.device("cpu"),
    )


@pytest.mark.parametrize(("name", "model"), sorted(BUILT_IN_PARAMS.items()))
def test_a_built_in_term_validates_its_params_with_its_model(
    name: str, model: type[MetricParams]
) -> None:
    assert metric_term_registration(name).params is model


@pytest.mark.parametrize("name", BUILT_IN_WITHOUT_PARAMS)
def test_a_built_in_term_with_no_params_takes_the_empty_model(name: str) -> None:
    assert metric_term_registration(name).params is EmptyParams


def test_the_built_in_terms_are_exactly_the_names_that_were_written_out() -> None:
    metric_term_registration("mse")

    assert set(METRIC_TERM_REGISTRY) == set(BUILT_IN_PARAMS) | set(
        BUILT_IN_WITHOUT_PARAMS
    )


@pytest.mark.parametrize(("name", "first"), sorted(FIRST_SHELL.items()))
def test_a_shell_band_term_starts_its_band_at_its_own_shell(
    name: str, first: int
) -> None:
    params = narrow(parse_params_for_metric(name, {}), ShellBandParams)

    assert params.min_shell == first
    assert params.max_shell is None


def test_authored_params_override_the_defaults_of_the_name() -> None:
    params = narrow(
        parse_params_for_metric("shell_energy_mid_k", {"min_shell": 3, "max_shell": 9}),
        ShellBandParams,
    )

    assert (params.min_shell, params.max_shell) == (3, 9)


def test_the_flags_of_the_built_in_terms_are_what_the_metrics_class_listed() -> None:
    metric_term_registration("mse")
    whole_state = {n for n, t in METRIC_TERM_REGISTRY.items() if t.whole_state}
    scratch = {n for n, t in METRIC_TERM_REGISTRY.items() if t.reads_scratch}
    shaped = {n for n, t in METRIC_TERM_REGISTRY.items() if t.requires_spatial_shape}
    equilibrium = {n for n, t in METRIC_TERM_REGISTRY.items() if t.reads_equilibrium}

    assert whole_state == {
        "thermo_second_law",
        "penalize_stability_scale",
        "second_law_equality",
    }
    assert scratch == {"jac_reg"}
    assert shaped == {
        "relative_kinetic_energy",
        "shell_energy_high_k",
        "shell_energy_high_k_excess",
        "shell_energy_low_k",
        "shell_energy_mid_k",
        "total_variation_diminishing",
        "spectral_error",
        "relative_spectral_error",
    }
    assert equilibrium == {"second_law_equality", "penalize_stability_scale"}


def test_a_config_validates_a_built_in_term_before_anything_imported_its_kernel() -> (
    None
):
    code = (
        "from neurde.config.components.metric_terms import parse_loss_map\n"
        "terms = parse_loss_map({'huber_loss': {'observables': ['a']}})\n"
        "assert terms is not None\n"
        "print(type(terms['huber_loss'].params).__name__)\n"
    )

    done = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )

    assert done.stdout.strip() == "HuberParams"


def test_an_unknown_term_is_refused_with_the_registered_names() -> None:
    with pytest.raises(ValueError, match=r"Unknown metric term 'nope'.*'mse'"):
        parse_loss_map({"nope": {"observables": ["density"]}})


def test_a_params_key_that_the_model_lacks_is_refused() -> None:
    with pytest.raises(ValidationError):
        parse_loss_map({"huber_loss": {"observables": ["a"], "params": {"nope": 1}}})


@pytest.mark.usefixtures("scaled_mean_term")
def test_a_registered_term_validates_its_params_with_its_model() -> None:
    terms = present(
        parse_loss_map(
            {
                "scaled_mean_for_test": {
                    "observables": ["density"],
                    "params": {"factor": 3.0},
                }
            }
        )
    )

    params = narrow(terms["scaled_mean_for_test"].params, ScaledMeanParams)
    assert params.factor == 3.0


@pytest.mark.usefixtures("scaled_mean_term")
def test_a_registered_term_takes_its_defaults_where_a_config_leaves_a_param_out() -> (
    None
):
    terms = present(
        parse_eval_map({"scaled_mean_for_test": {"observables": ["density"]}})
    )

    params = narrow(terms["scaled_mean_for_test"].params, ScaledMeanParams)
    assert params.factor == 5.0


@pytest.mark.usefixtures("scaled_mean_term")
def test_a_registered_term_is_what_a_config_that_names_it_runs() -> None:
    metrics = _metrics(
        {
            "scaled_mean_for_test": {
                "observables": ["density"],
                "scale": 2.0,
                "params": {"factor": 3.0},
            }
        }
    )
    pred = torch.full((1, 1, 2, 4, 4), 4.0)

    total, result = metrics(flat_sample({"density": pred}, {"density": pred}))

    assert result["scaled_mean_for_test-density"].item() == pytest.approx(24.0)
    assert total.item() == pytest.approx(24.0)


def test_a_registered_whole_state_term_refuses_the_string_all() -> None:
    register_metric_term("whole_for_test", whole_state=True)(
        lambda metrics, pred, target, batch=None, model=None, *, params: pred.sum()
    )
    try:
        with pytest.raises(ValueError, match=r"list \[all\]"):
            _metrics({"whole_for_test": {"observables": "all"}})
    finally:
        del METRIC_TERM_REGISTRY["whole_for_test"]


@pytest.mark.usefixtures("scaled_mean_term")
def test_a_second_registration_of_the_same_kernel_is_accepted() -> None:
    register_metric_term(
        "scaled_mean_for_test", params=ScaledMeanParams, defaults={"factor": 5.0}
    )(scaled_mean)

    assert metric_term_registration("scaled_mean_for_test").kernel is scaled_mean


@pytest.mark.usefixtures("scaled_mean_term")
def test_a_name_that_another_kernel_holds_is_refused() -> None:
    with pytest.raises(ValueError, match="scaled_mean_for_test"):
        register_metric_term("scaled_mean_for_test", params=ScaledMeanParams)(
            lambda metrics, pred, target, batch=None, model=None, *, params: pred.sum()
        )


def test_a_name_of_a_built_in_term_is_refused_to_another_kernel() -> None:
    with pytest.raises(ValueError, match="mse"):
        register_metric_term("mse")(
            lambda metrics, pred, target, batch=None, model=None, *, params: pred.sum()
        )

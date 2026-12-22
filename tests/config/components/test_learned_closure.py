# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""Learned-equilibrium learned closure config validation (neurde/config/components/learned_closure.py)."""

from __future__ import annotations

import warnings

import pytest
from neurde.config.components.learned_closure import (
    LearnedClosure,
    MhdGPercompCoeffMethodConfig,
    MhdGSharedCoeffVecHeadMethodConfig,
    MLPMethodConfig,
    RenormalizationConfig,
)

LAYERS = {
    "activation": "tanh",
    "coeff_layers": [4, 8, 8],
    "basis_layers": [2, 8, 8],
}


def test_learned_equilibrium_requires_explicit_renormalization() -> None:
    config = {
        "type": "learned_equilibrium",
        "input_observables": ["density", "velocity", "temperature"],
        "method": {"type": "mlp", **LAYERS},
    }
    with pytest.raises(ValueError, match="renormalization"):
        LearnedClosure.model_validate(config)


def test_learned_equilibrium_built_by_keyword_keeps_the_method_it_is_given() -> None:
    method = MLPMethodConfig(
        activation="relu", coeff_layers=[4, 8, 8], basis_layers=[2, 8, 8]
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        config = LearnedClosure(
            type="learned_equilibrium",
            method=method,
            renormalization=RenormalizationConfig(form="identity"),
        )

    assert config.method is method


@pytest.mark.parametrize(
    ("tag", "config_class"),
    [
        ("mlp", MLPMethodConfig),
        ("mhd_g_percomp_coeff", MhdGPercompCoeffMethodConfig),
        ("mhd_g_shared_coeff_vec_head", MhdGSharedCoeffVecHeadMethodConfig),
    ],
)
def test_the_type_of_a_method_selects_its_config_among_models_of_the_same_keys(
    tag: str, config_class: type
) -> None:
    config = LearnedClosure.model_validate(
        {
            "type": "learned_equilibrium",
            "renormalization": {"form": "identity"},
            "method": {"type": tag, **LAYERS},
        }
    )

    assert type(config.method) is config_class


def test_a_method_type_that_nothing_registers_is_refused_with_the_registered_ones() -> (
    None
):
    config = {
        "type": "learned_equilibrium",
        "renormalization": {"form": "identity"},
        "method": {"type": "no_such_method", **LAYERS},
    }
    with pytest.raises(ValueError, match="mhd_g_traceless2x2"):
        LearnedClosure.model_validate(config)


def test_a_method_block_without_its_type_is_refused() -> None:
    config = {
        "type": "learned_equilibrium",
        "renormalization": {"form": "identity"},
        "method": LAYERS,
    }
    with pytest.raises(ValueError, match="names its 'type'"):
        LearnedClosure.model_validate(config)


@pytest.mark.parametrize("key", ["head_layers", "constraint_mode"])
@pytest.mark.parametrize(
    "method", ["mhd_g_shared_coeff_vec_head", "mhd_g_percomp_coeff"]
)
def test_a_coefficient_method_refuses_the_keys_of_a_head_it_lacks(
    method: str, key: str
) -> None:
    config = {
        "type": "learned_equilibrium",
        "renormalization": {"form": "identity"},
        "output_layout": "vector_2",
        "input_observables": ["velocity", "magnetic_field"],
        "method": {
            "type": method,
            **LAYERS,
            key: [4, 8, 3] if key == "head_layers" else "traceless",
        },
    }
    with pytest.raises(ValueError, match=key):
        LearnedClosure.model_validate(config)


def test_a_renormalization_that_corrects_an_order_twice_is_refused() -> None:
    with pytest.raises(ValueError, match="an order twice"):
        RenormalizationConfig(form="softmax", correct=(1, 1))

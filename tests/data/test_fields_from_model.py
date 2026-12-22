# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""Component field catalogs for learned closure carriers built from a model
(`neurde/data/fields_from_model.py`)."""

from __future__ import annotations

import pytest
import torch
from neurde.config.components.learned_closure import LearnedClosure
from neurde.data.fields_from_model import fields_from_model
from neurde.equilibrium_closures import (
    plugins as _equilibrium_plugins,  # noqa: F401
)
from neurde.equilibrium_closures.learned.equilibrium import LearnedEquilibrium
from neurde.fields import Fields
from neurde.logging import NeurdeProcessLog
from tests.support.configs import lattice_config, learned_closure_config
from tests.support.contexts import grid_context

_test_log = NeurdeProcessLog("neurde.tests.component_field_catalog")


def test_learned_closure_catalog_accepts_system_parameter_feature():
    model = LearnedEquilibrium(
        population_label="F",
        model_config=learned_closure_config(
            {
                "type": "learned_equilibrium",
                "renormalization": {"form": "exponential"},
                "input_observables": [
                    "density",
                    "velocity",
                    "temperature",
                    "specific_heat_ratio",
                ],
                "method": {
                    "type": "mlp",
                    "activation": "relu",
                    "coeff_layers": [-1, 8, 8],
                    "basis_layers": [2, 8, 8],
                },
            },
            kind=LearnedClosure,
        ),
        lattice_config=lattice_config(
            "D2Q9", shifts=[0.0, 0.0], use_static_weights=True
        ),
        logger=_test_log,
        context=grid_context((4, 4)),
    )
    assert {"specific_heat_ratio", "Feq"} <= set(model.field_catalog.names())

    density = torch.ones(1, 1, 2, 2, dtype=torch.float64)
    velocity = torch.zeros(1, 2, 2, 2, dtype=torch.float64)
    temperature = torch.full_like(density, 1.0 / 3.0)
    gamma = torch.full((1, 1, 2, 2), 1.4, dtype=torch.float64)
    fields = fields_from_model(
        model,
        observables={
            "density": density,
            "velocity": velocity,
            "temperature": temperature,
            "specific_heat_ratio": gamma,
            "time": torch.zeros(1, 1),
            "time_index": torch.zeros(1, 1, dtype=torch.long),
        },
        units="lattice",
    )
    assert "specific_heat_ratio" in fields.observables


def test_learned_closure_fields_from_model_allows_loader_extra_observables():
    """Dataset bags may include observables beyond declared ``input_observables``."""
    model = LearnedEquilibrium(
        population_label="F",
        model_config=learned_closure_config(
            {
                "type": "learned_equilibrium",
                "renormalization": {"form": "exponential"},
                "input_observables": ["density", "velocity", "temperature"],
                "method": {
                    "type": "mlp",
                    "activation": "relu",
                    "coeff_layers": [4, 8, 8],
                    "basis_layers": [2, 8, 8],
                },
            },
            kind=LearnedClosure,
        ),
        lattice_config=lattice_config(
            "D2Q9", shifts=[0.0, 0.0], use_static_weights=True
        ),
        logger=_test_log,
        context=grid_context((4, 4)),
    )
    density = torch.ones(1, 1, 2, 2, dtype=torch.float64)
    fields = fields_from_model(
        model,
        observables={
            "density": density,
            "velocity": torch.zeros(1, 2, 2, 2, dtype=torch.float64),
            "temperature": torch.full_like(density, 1.0 / 3.0),
            "typo_macro": density,
        },
        units="lattice",
    )
    assert "typo_macro" in fields.observables
    assert model.field_catalog.get("typo_macro", "observables") is not None


def test_learned_closure_catalog_rejects_unknown_observable_on_strict_assign():
    """Direct catalog-backed assign still rejects undeclared names."""
    model = LearnedEquilibrium(
        population_label="F",
        model_config=learned_closure_config(
            {
                "type": "learned_equilibrium",
                "renormalization": {"form": "exponential"},
                "input_observables": ["density", "velocity", "temperature"],
                "method": {
                    "type": "mlp",
                    "activation": "relu",
                    "coeff_layers": [4, 8, 8],
                    "basis_layers": [2, 8, 8],
                },
            },
            kind=LearnedClosure,
        ),
        lattice_config=lattice_config(
            "D2Q9", shifts=[0.0, 0.0], use_static_weights=True
        ),
        logger=_test_log,
        context=grid_context((4, 4)),
    )
    density = torch.ones(1, 1, 2, 2, dtype=torch.float64)
    with pytest.raises(KeyError, match="Unknown field"):
        Fields.build(
            catalog=model.field_catalog,
            observables={
                "density": density,
                "velocity": torch.zeros(1, 2, 2, 2, dtype=torch.float64),
                "temperature": torch.full_like(density, 1.0 / 3.0),
                "typo_macro": density,
            },
        )

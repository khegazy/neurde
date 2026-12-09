# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""`neurde/config/components/metric_terms.py`: the loss map a case or task states."""

from __future__ import annotations

import pytest
import yaml
from neurde.config.components.evaluation import ComponentEvalConfig
from neurde.config.components.metric_terms import parse_loss_map
from neurde.config.components.training import ComponentTrainConfig
from neurde.config.plain import to_plain_value
from pydantic import BaseModel


def test_loss_term_config_accepts_the_cadence_fields_of_any_term() -> None:
    parsed = parse_loss_map(
        {
            "relative_mse": {"scale": 1.0, "mesoscopic": ["stability_scale"]},
            "jac_reg": {
                "scale": 0.1,
                "observables": "all",
                "every_n_steps": 100,
                "enabled": False,
                "monitor_only": False,
                "on_validation": False,
            },
        }
    )
    assert parsed is not None
    for name, every, enabled, on_validation in [
        ("jac_reg", 100, False, False),
        ("relative_mse", 1, True, True),
    ]:
        envelope = parsed[name].envelope
        assert envelope.every_n_steps == every
        assert envelope.enabled is enabled
        assert envelope.on_validation is on_validation


@pytest.mark.parametrize(
    "block",
    [
        pytest.param(
            {"loss": {"mse": {"scale": 1.0, "observables": "all"}}},
            id="observables-all",
        ),
        pytest.param(
            {
                "loss": {
                    "relative_kinetic_energy": {
                        "scale": 7.5,
                        "observables": ["velocity"],
                    },
                    "shell_energy_low_k": {
                        "scale": 10.0,
                        "observables": ["velocity"],
                        "params": {"max_shell": 12},
                    },
                    "shell_energy_mid_k": {
                        "scale": 2.0,
                        "observables": ["velocity"],
                        "params": {"min_shell": 12, "max_shell": 20},
                    },
                    "shell_energy_high_k_excess": {
                        "scale": 5.0,
                        "observables": ["velocity", "vorticity"],
                        "variable_scales": [1.0, 2.0],
                        "params": {"min_shell": 14},
                    },
                },
            },
            id="shell-energy-params",
        ),
    ],
)
def test_the_strict_training_schema_accepts_every_documented_loss_block(
    block: dict,
) -> None:
    """``observables: all`` and the shell-energy ``params`` are part of the strict task
    schema: a block that uses them composes, and each term keeps what it declared."""
    cfg = ComponentTrainConfig.model_validate({"loop": {"epochs": 1}, **block})

    assert cfg.loss is not None
    assert set(cfg.loss) == set(block["loss"])
    for name, raw in block["loss"].items():
        assert cfg.loss[name].envelope.observables == raw["observables"]


def _round_trip(config: BaseModel) -> BaseModel:
    return type(config).model_validate(
        yaml.safe_load(yaml.safe_dump(to_plain_value(config)))
    )


@pytest.mark.parametrize(
    "loss",
    [
        {"mse": {"observables": "all", "scale": 2.0, "monitor_only": True}},
        {
            "shell_energy_mid_k": {
                "observables": ["velocity"],
                "variable_scales": [2.0],
                "params": {"min_shell": 12, "max_shell": 20},
            },
            "thermo_second_law": {
                "observables": ["all"],
                "params": {"log_space": True},
            },
            "jac_reg": {
                "observables": "all",
                "every_n_steps": 100,
                "on_validation": True,
            },
        },
    ],
)
def test_a_saved_train_config_loads_again_with_the_terms_it_had(loss: dict) -> None:
    """The ``train_config.yaml`` beside a checkpoint is the config of its run: its loss
    is written in the form a recipe uses, so it parses back to the same terms."""
    config = ComponentTrainConfig.model_validate({"loop": {"epochs": 1}, "loss": loss})

    assert _round_trip(config) == config


def test_a_saved_eval_config_loads_again_with_the_terms_it_had() -> None:
    config = ComponentEvalConfig.model_validate(
        {
            "evaluation": {"l1": {"observables": "all"}},
            "training_eval": {
                "dataset": {"batch_size": 1},
                "evaluation": {
                    "shell_energy_low_k": {
                        "observables": ["velocity"],
                        "params": {"max_shell": 12},
                    }
                },
            },
        }
    )

    assert _round_trip(config) == config


@pytest.mark.parametrize("name", ["thermo_second_law", "second_law_equality"])
def test_a_thermo_penalty_has_no_l2_loss_type(name: str) -> None:
    """``l2`` was ``l1`` up to a floor, so the loss type refuses it."""
    with pytest.raises(ValueError, match="loss_type"):
        parse_loss_map({name: {"scale": 1.0, "params": {"loss_type": "l2"}}})

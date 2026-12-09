# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""The stabilizer configs (`neurde.config.components.stabilizer`): which fields each
model states, and which a model refuses because it would ignore them."""

from __future__ import annotations

import pytest
from neurde.calculators import registry
from neurde.config.components.stabilizer import (
    CNNStabilizerConfig,
    DEQStabilizerConfig,
    EntropyRootDEQStabilizerConfig,
    MLPStabilizerConfig,
)
from pydantic import ValidationError
from tests.support.configs import stabilizer_config

FILTER = {"function": {"type": "neq", "variations": ["L2"]}, "cutoff": 1e-3}
"""A ``filter_config`` block that the ``mlp`` type accepts."""

UNFILTERED: dict[str, dict[str, object]] = {
    "piecewise": {"tolerances": [1e-3], "scales": [2.0], "input_dists": ["F", "Feq"]},
    "entropy_limiter": {"mode": "trim", "input_dists": ["F", "Feq"]},
    "entropic": {"input_dists": ["F", "Feq"]},
    "kbc": {},
    "bgk": {},
    "cnn": {"conv_filters": [-1, 4], "conv_kernels": 3, "mlp_widths": [4, 1]},
    "deq": {"layer_widths": [-1, 4, 1]},
    "entropy_root_deq": {},
    "paper_entropy_root_deq": {},
}
"""One valid block of each type that has no filter, by ``type``."""


@pytest.mark.parametrize("kind", UNFILTERED)
def test_a_stabilizer_model_that_acts_in_every_cell_refuses_a_filter(kind: str) -> None:
    """
    Only the MLP reads a filter.

    Any other model would ignore the key, so it refuses it.
    """
    block = {"type": kind, **UNFILTERED[kind]}
    stabilizer_config(block)

    with pytest.raises(ValidationError, match="filter_config"):
        stabilizer_config({**block, "filter_config": FILTER})


@pytest.mark.parametrize("kind", ["piecewise", "entropy_limiter", "entropic"])
def test_a_numeric_stabilizer_model_states_the_populations_it_reads(kind: str) -> None:
    """
    The model reads ``F`` and ``Feq``, which it cannot guess.

    A block without ``input_dists`` is refused where it is validated, not by an
    ``assert`` when the model is built.
    """
    block = {"type": kind, **UNFILTERED[kind]}
    stabilizer_config(block)
    del block["input_dists"]

    with pytest.raises(ValidationError, match="input_dists"):
        stabilizer_config(block)


def test_the_mlp_states_the_filter_that_it_reads() -> None:
    config = stabilizer_config(
        {"type": "mlp", "layer_widths": [-1, 4, 1], "filter_config": FILTER},
        kind=MLPStabilizerConfig,
    )

    assert config.filter_config is not None
    assert config.filter_config.cutoff == 1e-3


DIFFERENTIATING = sorted(
    label
    for label, calc in registry.CALCULATOR_REGISTRY.items()
    if calc.Config.differentiates
)
"""The tags of the calculators that take a spatial derivative."""


def test_the_registry_has_calculators_that_differentiate() -> None:
    """The parametrized refusal below runs over at least the curl and the divergence."""
    assert {"vorticity", "dilatation"} <= set(DIFFERENTIATING)


@pytest.mark.parametrize("label", DIFFERENTIATING)
def test_a_filter_refuses_a_calculator_that_needs_a_grid(label: str) -> None:
    """The filter runs in a model with no grid, so a derivative would fail."""
    block = {
        "type": "mlp",
        "layer_widths": [-1, 4, 1],
        "filter_config": {"function": {"type": label}, "cutoff": 1e-3},
    }

    with pytest.raises(ValidationError, match=f"{label}.*no grid"):
        stabilizer_config(block)


def test_the_filter_does_not_make_a_checkpoint_incompatible() -> None:
    """Where the MLP runs does not change the function of its weights."""
    assert "filter_config" in MLPStabilizerConfig.INTERFACE_EXEMPT


@pytest.mark.parametrize(
    ("kind", "key", "block"),
    [
        ("mlp", "normalize", {"layer_widths": [-1, 4, 1]}),
        ("cnn", "conv_normalize", UNFILTERED["cnn"]),
        ("cnn", "mlp_normalize", UNFILTERED["cnn"]),
    ],
)
def test_a_network_refuses_the_normalization_that_it_cannot_build(
    kind: str, key: str, block: dict[str, object]
) -> None:
    """A network states no normalization, since it has no layer that could build one."""
    with pytest.raises(ValidationError, match=key):
        stabilizer_config({"type": kind, **block, key: True})


@pytest.mark.parametrize(
    ("kind", "extra"),
    [
        ("deq", {"layer_widths": [-1, 4, 1]}),
        ("entropy_root_deq", {}),
    ],
)
def test_the_deq_types_refuse_an_activation_they_do_not_have(
    kind: str, extra: dict[str, object]
) -> None:
    """An unknown name fails at validation and does not become ``relu``."""
    with pytest.raises(ValidationError, match="activation"):
        stabilizer_config({"type": kind, **extra, "activation": "swish"})


@pytest.mark.parametrize("activation", ["relu", "gelu", "silu", "tanh"])
def test_the_deq_types_take_every_activation_of_the_entropy_root_models(
    activation: str,
) -> None:
    deq = stabilizer_config(
        {"type": "deq", "layer_widths": [-1, 4, 1], "activation": activation},
        kind=DEQStabilizerConfig,
    )
    root = stabilizer_config(
        {"type": "entropy_root_deq", "activation": activation},
        kind=EntropyRootDEQStabilizerConfig,
    )

    assert deq.activation == root.activation == activation


def test_the_cnn_has_no_normalization_field() -> None:
    assert not {"conv_normalize", "mlp_normalize"} & set(
        CNNStabilizerConfig.model_fields
    )

# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""The collision configs (`neurde.config.collisions`): one model per ``(type, method)``,
which holds the keys its collision reads and refuses the others."""

from __future__ import annotations

import pytest
from neurde.calculators import registry
from neurde.config.collisions.bgk.bgk import BGKCollision
from neurde.config.collisions.common.base_collision import (
    COLLISION_CONFIGS,
    CollisionConfigBase,
)
from neurde.config.collisions.entropic.learned.cnn import EntropicCNNCollision
from neurde.config.collisions.entropic.learned.deq import EntropicDEQCollision
from neurde.config.collisions.entropic.learned.entropy_root_deq import (
    EntropicEntropyRootDEQCollision,
)
from neurde.config.collisions.entropic.learned.mlp import EntropicMLPCollision
from neurde.config.collisions.entropic.numeric.entropy_limiter import (
    EntropicEntropyLimiterCollision,
)
from neurde.config.collisions.entropic.numeric.newton import EntropicNewtonCollision
from neurde.config.collisions.entropic.numeric.piecewise import (
    EntropicPiecewiseCollision,
)
from neurde.config.collisions.filters.threshold import ThresholdFilterConfig
from neurde.config.collisions.kbc.numeric.closed_form import KBCClosedFormCollision
from neurde.config.collisions.learned.corbetta import CorbettaCollision
from neurde.config.collisions.learned_relaxation_rate.tau_net import TauNetCollision
from neurde.config.collisions.mrt.mrt import MRTCollision
from neurde.config.plain import to_plain_value
from neurde.config.plugins import ensure_package_plugins
from neurde.solver.lbm.collisions import collision_class
from neurde.solver.lbm.collisions.common.collision_registry import COLLISION_REGISTRY
from pydantic import ValidationError
from tests.support.assertions import present
from tests.support.cases import compose_case
from tests.support.configs import collision_config

NEWTON = {"type": "entropic", "method": "newton", "input_dists": ["F", "Feq"]}
FILTER = {
    "type": "threshold",
    "variable": "F",
    "calculator": {"type": "neq", "variations": ["L2"]},
    "cutoff": 1e-3,
}
"""A ``filter`` block that the entropic ``mlp`` method accepts."""

BLOCKS: dict[str, dict[str, object]] = {
    "piecewise": {
        "type": "entropic",
        "method": "piecewise",
        "tolerances": [1e-3],
        "scales": [2.0],
        "input_dists": ["F", "Feq"],
    },
    "entropy_limiter": {
        "type": "entropic",
        "method": "entropy_limiter",
        "mode": "trim",
        "input_dists": ["F", "Feq"],
    },
    "entropy_limiter_median": {
        "type": "entropic",
        "method": "entropy_limiter",
        "mode": "median",
        "input_dists": ["F", "Feq"],
    },
    "newton": NEWTON,
    "closed_form": {"type": "KBC", "method": "closed_form", "basis": "hermite"},
    "mrt": {"type": "MRT", "basis": "hermite"},
    "hrr": {"type": "MRT", "basis": "central_hermite", "sigma": 0.98},
    "bgk": {"type": "BGK"},
    "cnn": {
        "type": "entropic",
        "method": "cnn",
        "conv_filters": [-1, 4],
        "conv_kernels": 3,
        "mlp_widths": [4, 1],
    },
    "deq": {"type": "entropic", "method": "deq", "layer_widths": [-1, 4, 1]},
    "entropy_root_deq": {"type": "entropic", "method": "entropy_root_deq"},
    "paper_entropy_root_deq": {"type": "entropic", "method": "paper_entropy_root_deq"},
}
"""One valid block of each of several collisions, by name."""

UNFILTERED = [
    "entropy_limiter_median",
    "hrr",
    "bgk",
    "cnn",
    "deq",
    "entropy_root_deq",
    "paper_entropy_root_deq",
]
"""The blocks of :data:`BLOCKS` whose collision cannot skip a cell."""

FILTERED = ["piecewise", "entropy_limiter", "newton", "closed_form", "mrt"]
"""The blocks of :data:`BLOCKS` whose collision accepts a filter."""


def mlp(**fields: object) -> dict[str, object]:
    """A block of the entropic MLP with *fields*."""
    return {"type": "entropic", "method": "mlp", "layer_widths": [-1, 4, 1], **fields}


def test_every_collision_config_has_its_class_and_the_class_its_config() -> None:
    ensure_package_plugins("neurde.solver.lbm.collisions")

    assert set(COLLISION_CONFIGS.models) == set(COLLISION_REGISTRY)


@pytest.mark.parametrize(
    ("block", "model"),
    [
        ({"type": "BGK"}, BGKCollision),
        ({"type": "MRT", "basis": "orthogonal"}, MRTCollision),
        (NEWTON, EntropicNewtonCollision),
        (BLOCKS["piecewise"], EntropicPiecewiseCollision),
        (BLOCKS["entropy_limiter"], EntropicEntropyLimiterCollision),
        (BLOCKS["closed_form"], KBCClosedFormCollision),
        (mlp(), EntropicMLPCollision),
        (
            {"type": "learned", "method": "corbetta", "populations": ["F"]},
            CorbettaCollision,
        ),
    ],
)
def test_a_type_and_a_method_select_the_model_of_their_collision(
    block: dict[str, object], model: type
) -> None:
    assert type(COLLISION_CONFIGS.validate(block)) is model


@pytest.mark.parametrize(
    "block",
    [
        {"type": "BGK", "basis": "hermite"},
        {"type": "BGK", "ghost_rate": 1.0},
        {**NEWTON, "sigma": 0.9},
        {**BLOCKS["closed_form"], "rates": {"e": 1.5}},
        {**BLOCKS["closed_form"], "basis": "orthogonal"},
        {"type": "KBC", "method": "closed_form"},
        {"type": "MRT"},
    ],
)
def test_a_collision_refuses_a_key_it_does_not_read_and_needs_the_one_it_reads(
    block: dict[str, object],
) -> None:
    with pytest.raises(ValidationError):
        COLLISION_CONFIGS.validate(block)


@pytest.mark.parametrize(
    "block",
    [
        {"type": "KBC", "method": "newton", "basis": "hermite", "input_dists": ["F"]},
        {"type": "entropic", "method": "closed_form", "basis": "hermite"},
        {"type": "BGK", "method": "newton"},
    ],
)
def test_a_method_of_another_collision_is_refused(block: dict[str, object]) -> None:
    with pytest.raises(ValueError, match=repr(block["method"])):
        COLLISION_CONFIGS.validate(block)


@pytest.mark.parametrize("family", ["entropic", "KBC"])
def test_an_entropic_or_kbc_block_with_no_method_is_refused(family: str) -> None:
    with pytest.raises(ValueError, match=rf"\('{family}', None\)"):
        COLLISION_CONFIGS.validate({"type": family, "basis": "hermite"})


@pytest.mark.parametrize("centre", [1.0, 3.0, 0.5, 3.5])
@pytest.mark.parametrize(
    ("block", "scale"),
    [
        (mlp(), "alpha"),
        (
            {
                "type": "KBC",
                "method": "mlp",
                "basis": "hermite",
                "layer_widths": [-1, 1],
            },
            "gamma",
        ),
    ],
    ids=["entropic", "KBC"],
)
def test_a_learned_scale_whose_centre_is_off_its_open_interval_is_refused(
    block: dict[str, object], scale: str, centre: float
) -> None:
    """The interval of the scale is ``[1, 3]``: a centre on an end or outside it is
    refused, with the names of the family's fields."""
    with pytest.raises(
        ValidationError,
        match=rf"{scale}_init must lie strictly inside \[{scale}_min, {scale}_max\]",
    ):
        COLLISION_CONFIGS.validate({**block, f"{scale}_init": centre})


def test_a_case_refuses_a_learned_method() -> None:
    with pytest.raises(ValueError, match="numeric collision"):
        compose_case(
            "testing/minimal_weakly", ["collision@case.collision=entropic/learned/mlp"]
        )


@pytest.mark.parametrize("kind", UNFILTERED)
def test_a_collision_that_acts_in_every_cell_refuses_a_filter(kind: str) -> None:
    """
    Every config holds a filter, and a class that cannot skip a cell refuses it.

    The class would compute every cell and ignore the filter, so its check refuses it, at
    compose time and when the collision is built (``BaseCollision.check_filter``).
    """
    config = collision_config({**BLOCKS[kind], "filter": FILTER})

    with pytest.raises(ValueError, match="takes no filter"):
        collision_class(config).check_filter(config)


@pytest.mark.parametrize("kind", FILTERED)
def test_a_collision_that_can_skip_a_cell_accepts_a_filter(kind: str) -> None:
    config = collision_config({**BLOCKS[kind], "filter": FILTER})
    collision = collision_class(config)

    collision.check_filter(config)

    assert collision.accepts_filter


@pytest.mark.parametrize(
    "preset", ["bgk/bgk", "entropic/numeric/entropy_limiter", "mrt/hrr"]
)
def test_compose_refuses_a_filter_on_a_collision_that_takes_none(preset: str) -> None:
    """BGK, the limiter in its preset's ``median`` mode and MRT with ``sigma``."""
    with pytest.raises(ValueError, match="takes no filter"):
        compose_case(
            "testing/minimal_weakly",
            [
                f"collision@case.collision={preset}",
                "+case.collision.filter={type: threshold, variable: density, "
                "cutoff: 1.0}",
            ],
        )


@pytest.mark.parametrize(
    "overrides",
    [
        ["collision@case.collision=entropic/numeric/newton"],
        [
            "collision@case.collision=entropic/numeric/entropy_limiter",
            "case.collision.mode=trim",
        ],
        ["collision@case.collision=mrt/mrt"],
        ["collision@case.collision=kbc/numeric/closed_form"],
    ],
    ids=["newton", "entropy_limiter_trim", "mrt", "closed_form"],
)
def test_compose_accepts_a_filter_on_a_collision_that_skips_cells(
    overrides: list[str],
) -> None:
    run_cfg = compose_case(
        "testing/minimal_weakly",
        [
            *overrides,
            "+case.collision.filter={type: threshold, variable: density, cutoff: 1.0}",
        ],
    )

    assert present(run_cfg.case.collision).filter is not None


def test_a_collision_without_a_filter_keeps_its_dataset_key() -> None:
    """A ``None`` filter is dropped from the plain form that the dataset key hashes."""
    run_cfg = compose_case("testing/minimal_entropic", [])

    assert run_cfg.case.collision is not None
    assert run_cfg.case.collision.filter is None
    assert "filter" not in to_plain_value(run_cfg.case.collision)


def test_a_filter_config_is_frozen() -> None:
    config = collision_config(mlp(filter=FILTER), kind=EntropicMLPCollision)
    assert isinstance(config.filter, ThresholdFilterConfig)

    with pytest.raises(ValidationError, match="frozen"):
        config.filter.cutoff = 2.0  # ty: ignore[invalid-assignment]
    with pytest.raises(ValidationError, match="frozen"):
        config.filter.type = "other"  # ty: ignore[invalid-assignment]


def test_a_filter_of_an_unknown_type_is_refused_with_the_registered_types() -> None:
    with pytest.raises(ValidationError, match="threshold"):
        collision_config(mlp(filter={"type": "no_such_filter", "cutoff": 1.0}))


@pytest.mark.parametrize(
    ("calculator", "message"),
    [
        ({"type": "mach"}, "does not take a population"),
        ({"type": "neq", "dist_label": "G"}, "dist_label"),
    ],
)
def test_a_threshold_filter_refuses_a_calculator_that_does_not_take_its_variable(
    calculator: dict[str, object], message: str
) -> None:
    with pytest.raises(ValidationError, match=message):
        ThresholdFilterConfig(variable="F", calculator=calculator, cutoff=1.0)


def test_a_threshold_filter_reads_its_variable_through_its_calculator() -> None:
    labelled = ThresholdFilterConfig(
        variable="G", calculator={"type": "neq"}, cutoff=1.0
    )
    bare = ThresholdFilterConfig(variable="density", cutoff=1.0)

    assert labelled.input_dists == [labelled.labelled_calculator]
    assert getattr(labelled.labelled_calculator, "dist_label") == "G"  # noqa: B009
    assert bare.input_dists == ["density"]
    assert bare.labelled_calculator is None


@pytest.mark.parametrize("kind", ["piecewise", "entropy_limiter", "newton"])
def test_a_numeric_method_states_the_populations_it_reads(kind: str) -> None:
    """
    The model reads ``F`` and ``Feq``, which it cannot guess.

    A block without ``input_dists`` is refused where it is validated, not by an
    ``assert`` when the model is built.
    """
    block = dict(BLOCKS[kind])
    collision_config(block)
    del block["input_dists"]

    with pytest.raises(ValidationError, match="input_dists"):
        collision_config(block)


def test_the_mlp_states_the_filter_that_it_reads() -> None:
    config = collision_config(mlp(filter=FILTER), kind=EntropicMLPCollision)

    assert isinstance(config.filter, ThresholdFilterConfig)
    assert config.filter.cutoff == 1e-3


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
    block = mlp(
        filter={
            "type": "threshold",
            "variable": "F",
            "calculator": {"type": label},
            "cutoff": 1e-3,
        }
    )

    with pytest.raises(ValidationError, match=f"{label}.*no grid"):
        collision_config(block)


def test_the_filter_does_not_make_a_checkpoint_incompatible() -> None:
    """Where a network runs does not change the function of its weights."""
    assert "filter" in CollisionConfigBase.INTERFACE_EXEMPT
    assert CollisionConfigBase.INTERFACE_EXEMPT <= EntropicMLPCollision.INTERFACE_EXEMPT
    assert CollisionConfigBase.INTERFACE_EXEMPT <= TauNetCollision.INTERFACE_EXEMPT


@pytest.mark.parametrize(
    ("block", "key"),
    [
        (mlp(), "normalize"),
        (BLOCKS["cnn"], "conv_normalize"),
        (BLOCKS["cnn"], "mlp_normalize"),
    ],
)
def test_a_network_refuses_the_normalization_that_it_cannot_build(
    block: dict[str, object], key: str
) -> None:
    """A network states no normalization, since it has no layer that could build one."""
    with pytest.raises(ValidationError, match=key):
        collision_config({**block, key: True})


@pytest.mark.parametrize("kind", ["deq", "entropy_root_deq"])
def test_the_deq_methods_refuse_an_activation_they_do_not_have(kind: str) -> None:
    """An unknown name fails at validation and does not become ``relu``."""
    with pytest.raises(ValidationError, match="activation"):
        collision_config({**BLOCKS[kind], "activation": "swish"})


@pytest.mark.parametrize("activation", ["relu", "gelu", "silu", "tanh"])
def test_the_deq_methods_take_every_activation_of_the_entropy_root_models(
    activation: str,
) -> None:
    deq = collision_config(
        {**BLOCKS["deq"], "activation": activation}, kind=EntropicDEQCollision
    )
    root = collision_config(
        {**BLOCKS["entropy_root_deq"], "activation": activation},
        kind=EntropicEntropyRootDEQCollision,
    )

    assert deq.activation == root.activation == activation


def test_the_cnn_has_no_normalization_field() -> None:
    assert not {"conv_normalize", "mlp_normalize"} & set(
        EntropicCNNCollision.model_fields
    )


def test_a_swap_of_a_case_collision_keeps_the_keys_its_body_sets_and_is_refused() -> (
    None
):
    """
    The body of ``sod/subsonic`` tunes ``case.collision.scales`` over its preset.

    Hydra merges the body onto whichever preset is chosen, so a swap to BGK that does
    not delete ``scales`` is refused, and the message names the key.
    """
    with pytest.raises(ValueError, match="scales"):
        compose_case("sod/subsonic", ["collision@case.collision=bgk/bgk"])

    compose_case(
        "sod/subsonic", ["collision@case.collision=bgk/bgk", "~case.collision.scales"]
    )

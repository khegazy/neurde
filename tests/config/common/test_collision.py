# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""The collision configs (`neurde.config.common.collision`): one model per collision,
which holds the keys its collision reads and refuses the others."""

from __future__ import annotations

import pytest
from neurde.config.common.collision import (
    COLLISION_CONFIGS,
    BGKCollision,
    EntropicBGKCollision,
    KBCCollision,
    MRTCollision,
)
from neurde.config.components.stabilizer import STABILIZER_CONFIGS
from neurde.config.plugins import ensure_package_plugins
from neurde.solver.lbm.collisions.common.collision_registry import COLLISION_REGISTRY
from neurde.solver.lbm.collisions.common.stabilizer_registry import STABILIZER_REGISTRY
from pydantic import ValidationError

ENTROPIC = {"type": "entropic", "input_dists": ["F", "Feq"]}


def test_every_collision_and_stabilizer_config_has_its_class_and_the_class_its_config() -> (
    None
):
    ensure_package_plugins("neurde.solver.lbm.collisions")

    assert set(COLLISION_CONFIGS.models) == set(COLLISION_REGISTRY)
    assert set(STABILIZER_CONFIGS.models) == set(STABILIZER_REGISTRY)


@pytest.mark.parametrize(
    ("block", "model"),
    [
        ({"type": "BGK"}, BGKCollision),
        ({"type": "entropic_BGK"}, EntropicBGKCollision),
        ({"type": "KBC", "basis": "hermite"}, KBCCollision),
        ({"type": "MRT", "basis": "orthogonal"}, MRTCollision),
    ],
)
def test_a_type_selects_the_model_of_its_collision(
    block: dict[str, object], model: type
) -> None:
    assert type(COLLISION_CONFIGS.validate(block)) is model


@pytest.mark.parametrize(
    "block",
    [
        {"type": "BGK", "basis": "hermite"},
        {"type": "BGK", "ghost_rate": 1.0},
        {"type": "entropic_BGK", "sigma": 0.9},
        {"type": "KBC", "basis": "hermite", "rates": {"e": 1.5}},
        {"type": "KBC", "basis": "orthogonal"},
        {"type": "KBC"},
        {"type": "MRT"},
    ],
)
def test_a_collision_refuses_a_key_it_does_not_read_and_needs_the_one_it_reads(
    block: dict[str, object],
) -> None:
    with pytest.raises(ValidationError):
        COLLISION_CONFIGS.validate(block)


def test_a_collision_takes_the_stabilizers_of_its_own_and_refuses_the_rest() -> None:
    entropic = EntropicBGKCollision.model_validate(
        {"type": "entropic_BGK", "stabilizer": ENTROPIC}
    )
    assert entropic.stabilizer is not None
    assert entropic.stabilizer.type in EntropicBGKCollision.STABILIZERS_TAKEN

    with pytest.raises(ValidationError, match=r"takes its stabilizer from \['kbc'\]"):
        COLLISION_CONFIGS.validate(
            {"type": "KBC", "basis": "hermite", "stabilizer": ENTROPIC}
        )
    with pytest.raises(ValidationError, match="discards a stabilizer"):
        COLLISION_CONFIGS.validate({"type": "BGK", "stabilizer": ENTROPIC})

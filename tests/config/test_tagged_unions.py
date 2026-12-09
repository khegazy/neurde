# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""The members of a tagged config union (``PhysicsConfig``, ``ClosureConfig``, the
boundary faces, ...): a member written in Python names its own tag."""

from __future__ import annotations

import importlib
import pkgutil
from typing import Literal, get_args, get_origin

import neurde.config
import pytest
from neurde.config.common.boundary_conditions import NeumanFace
from neurde.config.physics.compressible_fluids import CompressibleFluidsPhysicsConfig
from neurde.config.tagged_unions import validate_physics_config
from pydantic import BaseModel, ValidationError


def tag_members() -> list[type[BaseModel]]:
    """Every config model whose ``type`` is one fixed word: the member of a union that
    word selects."""
    for module in pkgutil.walk_packages(neurde.config.__path__, "neurde.config."):
        importlib.import_module(module.name)
    found: dict[type[BaseModel], None] = {}
    pending = list(BaseModel.__subclasses__())
    while pending:
        model = pending.pop()
        pending.extend(model.__subclasses__())
        field = model.model_fields.get("type")
        if (
            model.__module__.startswith("neurde.config")
            and field is not None
            and get_origin(field.annotation) is Literal
            and len(get_args(field.annotation)) == 1
        ):
            found[model] = None
    return sorted(found, key=lambda model: f"{model.__module__}.{model.__qualname__}")


MEMBERS = tag_members()


def test_the_scan_finds_the_unions_members() -> None:
    assert NeumanFace in MEMBERS
    assert CompressibleFluidsPhysicsConfig in MEMBERS


@pytest.mark.parametrize("member", MEMBERS, ids=lambda model: model.__qualname__)
def test_a_union_member_defaults_to_its_own_tag(member: type[BaseModel]) -> None:
    (tag,) = get_args(member.model_fields["type"].annotation)

    assert member.model_fields["type"].default == tag


def test_a_plain_block_still_has_to_name_its_member() -> None:
    """The default is for a member built in Python; a dict does not get a guess."""
    with pytest.raises(ValidationError):
        validate_physics_config({"parameters": {"specific_heat_ratio": 1.4}})

# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Typed component configs built from the plain blocks a test authors.

The library takes the typed model; a test that writes the block as a dict builds the
model here, once, the way the compose boundary does.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import overload

from neurde.config.common.lattice import LatticeConfig
from neurde.config.components.closure_base import ClosureConfig, ClosureConfigBase
from neurde.config.components.stabilizer import StabilizerConfig
from neurde.config.tagged_unions import validate_closure_config
from neurde.config.tagged_unions import validate_physics_config as physics_config
from pydantic import BaseModel, TypeAdapter
from tests.support.assertions import narrow

_STABILIZER = TypeAdapter(StabilizerConfig)


@overload
def stabilizer_config(payload: Mapping[str, object]) -> StabilizerConfig: ...


@overload
def stabilizer_config[T: BaseModel](
    payload: Mapping[str, object], kind: type[T]
) -> T: ...


def stabilizer_config(
    payload: Mapping[str, object], kind: type[BaseModel] | None = None
) -> StabilizerConfig | BaseModel:
    """The concrete ``StabilizerConfig`` member a plain ``stabilizer:`` block names, as
    a *kind* when the test needs that member's own fields."""
    config = _STABILIZER.validate_python(payload)
    return config if kind is None else narrow(config, kind)


@overload
def learned_closure_config(payload: Mapping[str, object]) -> ClosureConfig: ...


@overload
def learned_closure_config[T: ClosureConfigBase](
    payload: Mapping[str, object], kind: type[T]
) -> T: ...


def learned_closure_config(
    payload: Mapping[str, object], kind: type[ClosureConfigBase] | None = None
) -> ClosureConfig:
    """The concrete closure config a plain closure block names, as a *kind* when the
    test needs that member's own fields."""
    config = validate_closure_config(dict(payload))
    return config if kind is None else narrow(config, kind)


def lattice_config(name: str = "D2Q9", **fields: object) -> LatticeConfig:
    """A ``LatticeConfig`` for the named velocity set."""
    return LatticeConfig.model_validate({"type": name, **fields})


__all__ = [
    "lattice_config",
    "learned_closure_config",
    "physics_config",
    "stabilizer_config",
]

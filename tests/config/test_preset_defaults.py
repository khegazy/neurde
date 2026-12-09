# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
A preset that fills a model states nothing the model would not default to.

``configs/physics/<type>.yaml``, ``configs/solver/finite_volume_dugks.yaml`` and
``configs/solver/lbm.yaml`` are the base presets of the models they fill: ``/physics: compressible_fluids`` is meant
to say what ``CompressibleFluidsPhysicsConfig()`` says. A value only the preset holds
makes a run written in Python a different run from the composed one (a different face
corrector, a missing Prandtl number), and nothing says so.

What a preset may state is what the model requires (a gas has to say its specific heat
ratio, a finite-volume run its CFL number) and the ``type`` that selects it. The other presets of a
group (``solver/finite_volume_semi_lagrangian``, ``lattice/d2q9``, ...) are variants, a choice and not a
default, and are not read here.
"""

from __future__ import annotations

import typing
from pathlib import Path

import pytest
import yaml
from neurde.config.components.solver import FiniteVolumeSolverConfig, LBMSolverConfig
from neurde.config.physics.base import PHYSICS_CONFIGS
from neurde.config.project import Project
from pydantic import BaseModel, ValidationError


def model_of(annotation: object) -> type[BaseModel] | None:
    """The config model inside an optional or tagged-union annotation, the first of a
    union (every member of a union a preset fills shares the fields it states)."""
    if isinstance(annotation, type) and issubclass(annotation, BaseModel):
        return annotation
    for argument in typing.get_args(annotation):
        found = model_of(argument)
        if found is not None:
            return found
    return None


def builds_empty(model: type[BaseModel]) -> bool:
    """Whether *model* states every field itself: a block nobody wrote is the block it
    defaults to, and not a block a case has to write."""
    try:
        model.model_validate({})
    except ValidationError:
        return False
    return True


def unrequired_leaves(
    model: type[BaseModel], block: dict[str, object], path: str = ""
) -> list[str]:
    """The leaves of *block* that *model* does not require, and the model's default for
    each is not the block's value."""
    differing = []
    for key, value in block.items():
        here = f"{path}.{key}" if path else key
        field = model.model_fields[key]
        nested = model_of(field.annotation)
        if key == "type":
            continue
        if isinstance(value, dict) and nested is not None:
            if field.is_required() or not builds_empty(nested):
                differing += unrequired_leaves(nested, value, here)
            elif field.get_default(call_default_factory=True) is None:
                differing.append(f"{here}: the model has none, the preset has {value}")
            else:
                differing += unrequired_leaves(nested, value, here)
        elif (
            not field.is_required()
            and field.get_default(call_default_factory=True) != value
        ):
            default = field.get_default(call_default_factory=True)
            differing.append(f"{here}: preset {value!r}, model {default!r}")
    return differing


def physics_presets() -> list[tuple[str, type[BaseModel]]]:
    return [
        (f"physics/{path.stem}", PHYSICS_CONFIGS.models[path.stem])
        for path in sorted((Project.current().configs / "physics").glob("*.yaml"))
    ]


BASE_PRESETS = [
    *physics_presets(),
    ("solver/finite_volume_dugks", FiniteVolumeSolverConfig),
    ("solver/lbm", LBMSolverConfig),
]


def test_the_scan_reads_every_physics() -> None:
    assert len(physics_presets()) == len(PHYSICS_CONFIGS.models)


@pytest.mark.parametrize(
    ("preset", "model"), BASE_PRESETS, ids=[name for name, _ in BASE_PRESETS]
)
def test_a_base_preset_states_only_what_its_model_requires(
    preset: str, model: type[BaseModel]
) -> None:
    block = yaml.safe_load(
        Path(Project.current().configs, f"{preset}.yaml").read_text()
    )

    assert unrequired_leaves(model, block) == []

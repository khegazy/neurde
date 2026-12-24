# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""`neurde/physics_schemes/registry.py`: every physics a case can select is complete."""

from __future__ import annotations

import typing

import neurde.physics_schemes.plugins  # noqa: F401  (populates PHYSICS_REGISTRY)
import pytest
from neurde.config.physics.base import PHYSICS_CONFIGS
from neurde.physics_schemes.base.physics_parameters import BasePhysicsParameters
from neurde.physics_schemes.registry import (
    PHYSICS_REGISTRY,
    get_grid_optimizer,
    get_physics_core_observables,
    list_grid_optimizer_types,
)


@pytest.mark.parametrize("physics_type", sorted(PHYSICS_REGISTRY))
def test_every_physics_declares_typed_parameters(physics_type: str) -> None:
    """
    Each registered physics names a typed physics-parameters class.

    The registry, not ``__subclasses__``: other tests define physics subclasses, and this
    is about the physics a case can actually select.
    """
    physics_cls = PHYSICS_REGISTRY[physics_type]

    assert issubclass(physics_cls.PhysicsParameters, BasePhysicsParameters)


def authored_parameters_by_physics_type() -> dict[str, type]:
    """What each ``physics:`` block's ``parameters`` is validated as."""
    out: dict[str, type] = {}
    for physics_type, config in PHYSICS_CONFIGS.models.items():
        (parameters,) = (
            t
            for t in typing.get_args(config.model_fields["parameters"].annotation)
            if t is not type(None)
        )
        out[str(physics_type)] = parameters
    return out


@pytest.mark.parametrize("physics_type", sorted(PHYSICS_REGISTRY))
def test_a_physics_parameters_are_built_from_the_block_its_case_authors(
    physics_type: str,
) -> None:
    """
    ``XPhysicsParameters`` is generic over the authored ``XParameters``, the model the
    ``physics:`` block validates ``parameters`` as.

    That is what types
    ``from_case_parameters`` and ``eos_temperature_scale``; nothing else ties them.
    """
    physics_parameters = PHYSICS_REGISTRY[physics_type].PhysicsParameters
    (declared,) = typing.get_args(getattr(physics_parameters, "__orig_bases__")[0])

    assert declared is authored_parameters_by_physics_type()[physics_type]


@pytest.mark.parametrize(
    "physics_type", sorted(set(PHYSICS_REGISTRY) - {"compressible_fluids"})
)
def test_a_physics_pins_the_temperature_scale_of_its_lattice_variance_or_none(
    physics_type: str,
) -> None:
    """A physics whose temperature is the lattice variance pins ``C_u^2``; the other
    non-compressible physics answer ``None``, so the temperature scale keeps its
    configured or default value."""
    parameters = PHYSICS_REGISTRY[physics_type].PhysicsParameters
    pinned = parameters.eos_temperature_scale(None, length=2.0, time=4.0)

    assert pinned == ((0.5**2) if parameters.lattice_variance else None)


@pytest.mark.parametrize("dimension", [2, 3])
@pytest.mark.parametrize("physics_type", sorted(PHYSICS_REGISTRY))
def test_registered_physics_has_distinct_recorded_observables(
    physics_type: str, dimension: int
) -> None:
    """Every physics records something, and names each observable once."""
    names = PHYSICS_REGISTRY[physics_type].core_observables(dimension)

    assert names, f"{physics_type} has no core observables at D={dimension}"
    assert len(names) == len(set(names)), f"duplicate names for {physics_type}"


PHYSICS_WITHOUT_A_GRID_DERIVATION = frozenset({"compressible_mhd"})
"""
Physics with no similarity number to match: the optimal grid is the one whose relaxation
time puts the viscosity a case asks for in the stable window, and the vectorial MHD's
viscosity is authored (a relaxation excess, a Reynolds number or a viscosity) rather than
matched to a similarity number (`docs/notes/plans/compressible_mhd_followups.md`)."""


def test_every_physics_that_derives_a_grid_is_registered() -> None:
    assert list_grid_optimizer_types() == sorted(
        set(PHYSICS_REGISTRY) - PHYSICS_WITHOUT_A_GRID_DERIVATION
    )


def test_unknown_physics_names_the_supported_ones() -> None:
    with pytest.raises(KeyError, match="weakly_compressible_isothermal_fluids"):
        get_grid_optimizer("no_such_physics")


@pytest.mark.parametrize("dimension", [1, 2, 3])
@pytest.mark.parametrize("physics_type", sorted(PHYSICS_REGISTRY))
def test_looking_a_physics_up_by_name_gives_its_class_s_observables(
    physics_type: str, dimension: int
) -> None:
    assert get_physics_core_observables(physics_type, dimension) == PHYSICS_REGISTRY[
        physics_type
    ].core_observables(dimension)


@pytest.mark.parametrize("physics_type", [None, "", "not_a_physics"])
def test_an_unknown_physics_has_no_observables_yet(physics_type: str | None) -> None:
    """Compose time leaves them to be resolved at forward time."""
    assert get_physics_core_observables(physics_type, 2) == []

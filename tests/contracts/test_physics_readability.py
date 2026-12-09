# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
How a physics is read (`neurde/physics_schemes`): a reader of a physics' file finds where
each thing is implemented without knowing Python's inheritance rules.

* A capability (`neurde/physics_schemes/common/capabilities.py`) is an interface: it
  names methods, and carries none. What it names is written in the physics' own class,
  or in the one base class of its chain. `MultipoleSourceTarget`
  (`neurde/physics_schemes/common/multipole.py`) is the one exception, and it carries
  only the declaration of units (`unit_dimensions`).
* A physics inherits along one line (`MHD` -> `IsothermalPhysics` -> `ViscousPhysics`
  -> `BasePhysics`), then lists capabilities. No two code-carrying classes are siblings,
  except that `MultipoleSourceTarget` is listed after the base class.
* `neurde/physics_schemes/base` is what every physics implements or declares, and imports
  nothing from `neurde/physics_schemes/common`, which builds on it.
* The members of `BasePhysics` and of every physics are in one order, under banners
  (`tests/support/physics_layout.py`): a method is where a reader of another physics
  expects it.
"""

from __future__ import annotations

import abc
import ast
import inspect
from pathlib import Path

import neurde
import neurde.physics_schemes.plugins  # noqa: F401  (populates PHYSICS_REGISTRY)
import pytest
from neurde.fields.variables.reads import ReadsVariables
from neurde.physics_schemes.common import capabilities
from neurde.physics_schemes.common.multipole import MultipoleSourceTarget
from neurde.physics_schemes.registry import PHYSICS_REGISTRY
from tests.support.physics_layout import (
    GROUPS,
    banner,
    group_of,
    listed_capabilities,
)

PHYSICS_ROOT = Path(neurde.__file__).parent / "physics_schemes"
CAPABILITIES = [
    cls
    for _, cls in inspect.getmembers(capabilities, inspect.isclass)
    if cls.__module__ == capabilities.__name__
]
PLUMBING = {abc.ABC, object, ReadsVariables}
CODE_CARRYING_CAPABILITY = MultipoleSourceTarget
"""The one capability that carries code, and it carries a unit declaration only."""


def _is_abstract(member: object) -> bool:
    function = member.fget if isinstance(member, property) else member
    return bool(getattr(function, "__isabstractmethod__", False))


@pytest.mark.parametrize(
    "capability", CAPABILITIES, ids=[cls.__name__ for cls in CAPABILITIES]
)
def test_a_capability_names_methods_and_carries_no_code(capability: type) -> None:
    carried = [
        name
        for name, member in vars(capability).items()
        if (inspect.isfunction(member) or isinstance(member, property | staticmethod))
        and not name.startswith("__")
        and not _is_abstract(member)
    ]

    assert not carried, (
        f"{capability.__name__} carries {carried}: write it in the physics that lists "
        "the capability, or in the base class of its chain"
    )


@pytest.mark.parametrize("name", sorted(PHYSICS_REGISTRY))
def test_a_physics_inherits_along_one_line_and_then_lists_capabilities(
    name: str,
) -> None:
    physics = PHYSICS_REGISTRY[name]
    chain = [
        cls
        for cls in physics.__mro__
        if cls not in CAPABILITIES
        and cls not in PLUMBING
        and cls is not CODE_CARRYING_CAPABILITY
        and cls.__module__ != "typing"
    ]

    for cls in chain:
        parents = [
            base
            for base in cls.__bases__
            if base not in CAPABILITIES
            and base not in PLUMBING
            and base is not CODE_CARRYING_CAPABILITY
            and base.__module__ != "typing"
        ]
        assert len(parents) <= 1, (
            f"{cls.__name__} has {len(parents)} code-carrying bases "
            f"({[p.__name__ for p in parents]}): a physics inherits along one line"
        )


def test_the_one_capability_that_carries_code_carries_only_a_unit_declaration() -> None:
    carried = {
        name
        for name, member in vars(CODE_CARRYING_CAPABILITY).items()
        if (inspect.isfunction(member) or isinstance(member, classmethod | property))
        and not name.startswith("__")
    }

    assert carried == {"unit_dimensions"}


def test_a_physics_lists_the_code_carrying_capability_after_the_base_of_its_chain() -> (
    None
):
    listing = {
        name: physics.__bases__
        for name, physics in PHYSICS_REGISTRY.items()
        if issubclass(physics, CODE_CARRYING_CAPABILITY)
    }

    assert listing, "no physics lists the capability"
    for name, bases in listing.items():
        assert CODE_CARRYING_CAPABILITY in bases, f"{name} does not list it itself"
        assert bases.index(CODE_CARRYING_CAPABILITY) > 0, (
            f"{name} lists the capability before the base class of its chain"
        )


def test_the_base_of_physics_imports_nothing_from_common() -> None:
    importing: list[str] = []
    for path in sorted((PHYSICS_ROOT / "base").glob("*.py")):
        for node in ast.walk(ast.parse(path.read_text())):
            names = (
                [node.module or ""]
                if isinstance(node, ast.ImportFrom)
                else [alias.name for alias in node.names]
                if isinstance(node, ast.Import)
                else []
            )
            if any(
                n == "neurde.physics_schemes.common"
                or n.startswith("neurde.physics_schemes.common.")
                for n in names
            ):
                importing.append(path.name)

    assert not importing, (
        f"neurde/physics_schemes/base imports neurde.physics_schemes.common: {importing}"
    )


PHYSICS_FILES = {
    "BasePhysics": "base",
    "Acoustic": "acoustic",
    "CompressibleFluids": "compressible_fluids",
    "CompressibleMhd": "compressible_mhd",
    "MHD": "mhd",
    "ShallowWater": "shallow_water",
    "WeaklyCompressibleIsothermalFluids": "weakly_compressible_isothermal_fluids",
}


@pytest.mark.parametrize("name", PHYSICS_FILES)
def test_the_methods_of_a_physics_are_in_the_one_order_under_banners(name: str) -> None:
    source = (PHYSICS_ROOT / PHYSICS_FILES[name] / "physics.py").read_text()
    cls = next(
        node
        for node in ast.parse(source).body
        if isinstance(node, ast.ClassDef) and node.name == name
    )
    capabilities = listed_capabilities(cls)
    placed = [
        (member.name, *group_of(member.name, capabilities)[:2])
        for member in cls.body
        if isinstance(member, ast.FunctionDef)
    ]

    groups_used: list[int] = []
    for (before, group_b, at_b), (after, group_a, at_a) in zip(placed, placed[1:]):
        assert group_b <= group_a, (
            f"{after} ({GROUPS[group_a][0]}) follows {before} ({GROUPS[group_b][0]}): "
            "the order is DECLARATIONS, BINDING, STATE, RELAXATION, SOURCES, LBM STEP, "
            "CAPABILITIES, SPECIFICS, CHECKS AND REPORTS"
        )
        if group_b == group_a and GROUPS[group_a][0] != "SPECIFICS":
            assert at_b <= at_a, f"{after} follows {before} out of order"
    for _, group, _ in placed:
        if group not in groups_used:
            groups_used.append(group)
    for group in groups_used:
        assert banner(GROUPS[group][0]) in source, (
            f"{name}: no banner {GROUPS[group][0]}"
        )

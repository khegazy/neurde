# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The mass observable is the physics', not a literal: ``density`` for a gas, ``height``
for a shallow layer (`docs/notes/research/lbm_conformance_matrix.md`, "Directions").

A generic edge of the LBM (a face, a wall, the sponge, the rollout, the monitors, the
readers) asks its physics (`PopulationModel.mass_observable`, or
`neurde.physics_schemes.registry.mass_observable_names` where there is a file and no
physics) and never names the quantity. What may name it is a component of a gas: a
closure, a stabilizer, a face or an obstacle whose physics is the gas's pressure law,
which a physics that records no density refuses at build (`reads`, or the physics
parameters it takes). Reading ``height`` as ``density`` there would run and be wrong (a
shallow layer's pressure is ``g h^2 / 2``, not ``rho theta``), so those stay, and are
listed here with why. The list only shrinks: a file that no longer names the quantity
must leave it.
"""

from __future__ import annotations

import ast
from pathlib import Path

import neurde
import pytest

ROOT = Path(neurde.__file__).parent
MASS_NAMES = frozenset({"density", "height"})

SCANNED = (
    "solver/lbm",
    "solver/base",
    "ibm",
    "equilibrium_closures",
    "calculators",
    "obstacles",
    "simulation",
    "io",
    "utils",
    "data",
)

GAS_COMPONENT = (
    "a component of a gas, refused on a physics with no `density` (`reads`, or the "
    "gas parameters it needs): its physics is the pressure law p = rho theta"
)
ALLOWED: dict[str, str] = {
    "equilibrium_closures/numeric/entropic.py": GAS_COMPONENT,
    "equilibrium_closures/numeric/extended.py": GAS_COMPONENT,
    "equilibrium_closures/numeric/levermore.py": GAS_COMPONENT,
    "equilibrium_closures/numeric/levermore_isothermal.py": GAS_COMPONENT,
    "equilibrium_closures/numeric/linear_flux.py": GAS_COMPONENT,
    "equilibrium_closures/numeric/mhd.py": GAS_COMPONENT,
    "equilibrium_closures/numeric/polynomial.py": (
        "the shallow layer's equilibrium (`physics_type: swe`), which names `height` for "
        "it (the physics' own equilibrium: `lbm_conformance_matrix.md`); the isothermal "
        "expansion reads the physics' mass observable"
    ),
    "calculators/macroscopic.py": "the MHD regime numbers",
    "solver/lbm/boundaries/domain/characteristic_outflow.py": (
        "the characteristic faces of a gas, which need its parameters"
    ),
    "solver/lbm/boundaries/parameter_resolvers.py": (
        "the viscous characteristic speed of a gas (mu / rho)"
    ),
    "simulation/scales.py": "the `density` gauge of the unit system, not an observable",
    "io/rollout/marginals.py": "the default fields of the marginal statistics, a gas's",
    "data/synthetic/riemann_sampling.py": (
        "the states of an ideal gas's Riemann problems, sampled as a gas's"
    ),
}
"""Where a generic module still names a mass observable, and why."""


def named_in(path: Path) -> list[int]:
    """The lines of *path* with a string constant that is a mass observable."""
    tree = ast.parse(path.read_text())
    return sorted(
        {
            node.lineno
            for node in ast.walk(tree)
            if isinstance(node, ast.Constant) and node.value in MASS_NAMES
        }
    )


PHYSICS_OF_THE_FAMILY = ROOT / "solver/lbm/physics"
"""The physics classes of the family: they are the physics, not a generic module."""

FILES = sorted(
    path.relative_to(ROOT).as_posix()
    for root in SCANNED
    for path in (ROOT / root).rglob("*.py")
    if PHYSICS_OF_THE_FAMILY not in path.parents and named_in(path)
)


@pytest.mark.parametrize("file", FILES)
def test_a_generic_module_does_not_name_a_mass_observable(file: str) -> None:
    assert file in ALLOWED, (
        f"{file} names a mass observable at lines {named_in(ROOT / file)}: ask the "
        "physics (`PopulationModel.mass_observable`, or "
        "`neurde.physics_schemes.registry.mass_observable_names` with no physics), or, if the "
        "module is a gas's, list it in ALLOWED with the reason"
    )


@pytest.mark.parametrize("file", sorted(ALLOWED))
def test_a_module_that_no_longer_names_a_mass_observable_leaves_the_list(
    file: str,
) -> None:
    assert file in FILES, f"{file} names no mass observable now: remove it from ALLOWED"

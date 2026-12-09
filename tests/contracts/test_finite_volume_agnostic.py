# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The finite-volume solver asks its physics: it names neither the quantity a physics conserves nor a physics class
(`docs/issues`, the physics-solver-agnostic plan, slice P0).

Three meters:

* the literal names of a mass observable (``density``, ``height``) in the finite-volume tree:
  none, since the edges slice (every one is `Kinetics.mass`);
* the physics and physics-parameter classes the finite-volume tree imports: none, since the
  thermodynamics slice (a gas's heat capacity and Prandtl number are the physics'
  `GasThermodynamics`);
* a physics whose conserved density is named ``mass`` (`tests/support/mass_physics.py`),
  which steps on the finite-volume solver exactly as the physics that calls it ``density`` does.

The first two are plain assertions. What the frame needs, ``velocity`` and
``temperature``, is not counted: the gauge is the finite-volume solver's own.
"""

from __future__ import annotations

import ast
from collections import Counter
from pathlib import Path

import neurde
import pytest
import torch
from neurde.fields import Fields
from neurde.initialization.context import InitializeContext
from neurde.initialization.loader import stage_boundary
from tests.support.cases import compose_case
from tests.support.finite_volume_solver import finite_volume_solver
from tests.support.mass_physics import MASS, mass_named_physics, mass_uniform_state
from tests.support.solvers import fresh_solver_for, solver_default_dtype

ROOT = Path(neurde.__file__).parent
FINITE_VOLUME_PARTS = ("solver/finite_volume", "grad", "kinetic")
MASS_NAMES = frozenset({"density", "height"})

PHYSICS_PACKAGES = frozenset(
    {
        "acoustic",
        "compressible_fluids",
        "compressible_mhd",
        "mhd",
        "shallow_water",
        "weakly_compressible_isothermal_fluids",
    }
)


PHYSICS_OF_THE_FAMILY = ROOT / "solver/finite_volume/physics"
"""The physics classes of the family: they are the physics, not the tree that reads it."""


def finite_volume_files() -> list[Path]:
    return sorted(
        path
        for d in FINITE_VOLUME_PARTS
        for path in (ROOT / d).rglob("*.py")
        if PHYSICS_OF_THE_FAMILY not in path.parents
    )


def key(path: Path) -> str:
    return str(path.relative_to(ROOT))


def test_the_finite_volume_tree_names_no_mass_observable() -> None:
    """The quantity a physics conserves (``density``, ``height``) is read from its
    physics (`Kinetics.mass`), never spelled out in the tree."""
    found = Counter[str]()
    for path in finite_volume_files():
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.Constant) and node.value in MASS_NAMES:
                found[key(path)] += 1

    assert dict(found) == {}


def test_the_finite_volume_tree_imports_no_physics() -> None:
    """What the finite-volume solver needs of a physics it asks the physics for (`BasePhysics`, the
    capabilities of `neurde.physics_schemes.common.capabilities`): no file of its tree
    names a physics' class or parameters."""
    found: dict[str, tuple[str, ...]] = {}
    for path in finite_volume_files():
        names: list[str] = []
        for node in ast.walk(ast.parse(path.read_text())):
            if not isinstance(node, ast.ImportFrom) or node.module is None:
                continue
            parts = node.module.split(".")
            if (
                parts[:2] == ["neurde", "physics_schemes"]
                and parts[2:3]
                and (parts[2] in PHYSICS_PACKAGES)
            ):
                names.extend(alias.name for alias in node.names)
        if names:
            found[key(path)] = tuple(sorted(names))

    assert found == {}


CASE = "testing/finite_volume_weakly_compressible_2d"
TRANSPORTS = {
    "face_flux": (),
    "semi_lagrangian": (
        "~case.solver.transport",
        "++case.solver.transport={type: semi_lagrangian}",
    ),
}
"""The two transports of the finite-volume solver, by the overrides that move the case from one to the
other."""


def five_steps(mass: str, overrides: tuple[str, ...]) -> Fields:
    """Five steps of the periodic weakly compressible case from a shear state whose
    conserved density is held under *mass* (the physics', whatever it is named)."""
    solver = fresh_solver_for(CASE, *overrides)
    solver = finite_volume_solver(solver)
    with torch.no_grad(), solver_default_dtype(solver):
        like = torch.ones(
            (1, 1, *solver.context.grid.counts),
            dtype=solver.numeric.dtype,
        )
        density, velocity = mass_uniform_state(like)
        fields = stage_boundary(
            solver.make_fields(
                dists={},
                mesoscopic={},
                observables={
                    mass: density,
                    "velocity": velocity,
                    "temperature": torch.ones_like(density),
                },
            ),
            InitializeContext.from_run(compose_case(CASE, overrides)),
            solver=solver,
        )
        fields = solver.seed_populations_from_observables(fields)
        return solver(fields, pred_length=5, save_results=False)


@pytest.mark.parametrize("transport", TRANSPORTS)
def test_a_physics_whose_conserved_density_is_named_mass_steps_on_finite_volume_as_the_same_physics_does(
    transport: str,
) -> None:
    """The weakly compressible case with its one observable renamed ``mass`` takes the
    same five steps, to the bit, as the physics that calls it ``density``: finite-volume solver reads
    the name from its physics, and nothing else about the run changes."""
    reference = five_steps("density", TRANSPORTS[transport])
    with mass_named_physics():
        named = five_steps(MASS, TRANSPORTS[transport])

    assert "density" not in named.observables
    assert torch.equal(named.observables[MASS], reference.observables["density"])
    assert torch.equal(named.observables["velocity"], reference.observables["velocity"])
    assert torch.equal(named.dists["ft"], reference.dists["ft"])
    assert bool(torch.isfinite(named.observables[MASS]).all())

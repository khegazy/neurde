# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Every shipped preset of the component groups composes, and builds where it can.

A preset that drifted from the config model it fills (a renamed key, a method that no
longer exists) is found only when a case selects it, which for most of them is never in
the suite. Each preset under ``configs/<group>/`` is attached to the smallest case of
each physics (`tests.support.cases.MINIMAL_LBM_CASES`) with the override spelling the case
files use, composed into a validated run and, for the groups a solver is built from,
built. A grid the attachment states stays; the others are 8 cells a side. A preset passes when one case takes it: a collision or a closure belongs to one
physics, so the others legitimately refuse it. A preset no case takes fails with what each
refused it for.

Not here: ``physics``, ``lattice``, ``boundary_conditions`` and ``finite_volume`` presets (the case smokes build
every shipped case, and each case selects them), and the groups no case composes into a
solver (task, loss, optimizer, launch, ...).
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path

import pytest
from neurde.config.components.closure_base import CLOSURE_CONFIGS
from neurde.config.project import Project
from tests.support.cases import MINIMAL_LBM_CASES, compose_case
from tests.support.solvers import build_solver

SMALL_GRID = "case.discretization.spatial.grid=[8,8]"

Attachment = tuple[str, tuple[str, ...]]
"""A case, and the overrides that select the preset on it."""


@dataclass(frozen=True)
class PresetGroup:
    directory: str
    attachments: Callable[[str], Iterator[Attachment]]
    builds_a_solver: bool = True


def _on_every_physics(*overrides: str) -> Callable[[str], Iterator[Attachment]]:
    """The same overrides on each minimal case; ``{preset}`` is the preset's name."""

    def attachments(preset: str) -> Iterator[Attachment]:
        for case in MINIMAL_LBM_CASES:
            yield case, tuple(item.format(preset=preset) for item in overrides)

    return attachments


def _learned_closure(preset: str) -> Iterator[Attachment]:
    yield (
        "testing/minimal",
        (f"+equilibrium_closure/learned@model.equilibrium_closure.F={preset}",),
    )
    yield (
        "testing/minimal_compressible",
        (f"+equilibrium_closure/learned@model.equilibrium_closure.G={preset}",),
    )


def _forcing(preset: str) -> Iterator[Attachment]:
    # The weak-fluid physics: a random-mode forcing supports no other, and Guo forcing
    # needs BGK and a polynomial equilibrium (the case's entropic ones fail it).
    yield (
        "testing/minimal_weakly",
        (
            "collision@case.collision=bgk",
            "++case.collision.stabilizer=null",
            "++case.equilibrium_closure.F=polynomial",
            f"+forcing@case.physics.forcing_term={preset}",
        ),
    )


def _eddy(preset: str) -> Iterator[Attachment]:
    selected = f"+subgrid/eddy@case.subgrid.eddy={preset}"
    yield from _on_every_physics(selected)(preset)
    # A closure of a three-dimensional flow (sigma) is refused on every minimal case.
    yield (
        "taylor_green_vortex/Re-1600_Ma-1en1_3d",
        (selected, "case.discretization.spatial.grid=[8,8,8]"),
    )


def _shock(preset: str) -> Iterator[Attachment]:
    # A sensor takes ratios of the pressure of a gas: a physics with an absolute
    # pressure takes it, and one with a fluctuation or none refuses it.
    selected = f"+subgrid/shock@case.subgrid.shock={preset}"
    yield from _on_every_physics(selected)(preset)


def _collision(preset: str) -> Iterator[Attachment]:
    selected = f"collision@case.collision={preset}"
    yield from _on_every_physics(selected)(preset)
    # A KBC collision takes its stabilizer from the stabilizer of its own.
    yield from _on_every_physics(
        selected, "collision/stabilizer@case.collision.stabilizer=kbc"
    )(preset)
    # A collision that reads no scale refuses the case's entropic stabilizer,
    # and the hybrid recursive regularized one takes only the weakly compressible physics.
    yield (
        "testing/minimal_weakly",
        (selected, "++case.collision.stabilizer=null"),
    )


def _stabilizer(preset: str) -> Iterator[Attachment]:
    # A case that ships a stabilizer has the preset swapped in, and one that ships none
    # takes it added: each spelling composes on the cases of the other kind only.
    for selected in (
        "collision/stabilizer@case.collision.stabilizer={preset}",
        "+collision/stabilizer@case.collision.stabilizer={preset}",
    ):
        yield from _on_every_physics(selected)(preset)
        # A KBC stabilizer reads the shear ghost only the KBC collision leaves.
        yield from _on_every_physics("collision@case.collision=kbc", selected)(preset)


def _closure(preset: str) -> Iterator[Attachment]:
    yield from _on_every_physics("++case.equilibrium_closure.F={preset}")(preset)
    # MHD's magnetic population is the one a closure of its own is for.
    yield (
        "testing/minimal_mhd",
        (f"++case.equilibrium_closure.Gmag={preset}",),
    )
    # The vectorial compressible MHD has a population of its own for each variable.
    for label in ("Gmom", "G", "Gmag"):
        yield (
            "testing/minimal_compressible_mhd",
            (f"++case.equilibrium_closure.{label}={preset}",),
        )


GROUPS = {
    "collision": PresetGroup("collision", _collision),
    "subgrid/eddy": PresetGroup("subgrid/eddy", _eddy),
    "subgrid/shock": PresetGroup("subgrid/shock", _shock),
    "conservation_monitor": PresetGroup(
        "conservation_monitor",
        _on_every_physics("+conservation_monitor@case.conservation_monitor={preset}"),
    ),
    "collision/stabilizer": PresetGroup("collision/stabilizer", _stabilizer),
    "forcing": PresetGroup("forcing", _forcing),
    "collision/stabilizer/learned": PresetGroup(
        "collision/stabilizer/learned",
        _on_every_physics(
            "+collision/stabilizer/learned@model.stabilizer={preset}",
        ),
        builds_a_solver=False,
    ),
    "equilibrium_closure/learned": PresetGroup(
        "equilibrium_closure/learned", _learned_closure, builds_a_solver=False
    ),
}


NUMERIC_CLOSURES = (
    "entropic",
    "extended",
    "flux_energy",
    "flux_mass",
    "flux_momentum",
    "levermore",
    "levermore_isothermal",
    "mhd_f",
    "mhd_g",
    "polynomial",
)
"""
The numeric closures a case states by their ``type`` alone.

They have no preset file.
"""


def _presets() -> Iterator[object]:
    closures = PresetGroup("equilibrium_closure", _closure)
    for name in NUMERIC_CLOSURES:
        yield pytest.param(closures, name, id=f"equilibrium_closure/numeric/{name}")
    for name, group in GROUPS.items():
        for path in sorted(
            (Path(Project.current().configs) / group.directory).glob("*.yaml")
        ):
            yield pytest.param(group, path.stem, id=f"{name}/{path.stem}")


def _refusals(group: PresetGroup, preset: str) -> list[str] | None:
    """What each case refused the preset for, or ``None`` when one took it."""
    refusals = []
    for case, overrides in group.attachments(preset):
        try:
            sized = any(
                o.startswith("case.discretization.spatial.grid") for o in overrides
            )
            run_cfg = compose_case(
                case, overrides if sized else (*overrides, SMALL_GRID)
            )
            if group.builds_a_solver:
                build_solver(run_cfg)
        except Exception as exc:
            first_line = str(exc).splitlines()[0]
            refusals.append(f"{case}: {type(exc).__name__}: {first_line}")
        else:
            return None
    return refusals


@pytest.mark.parametrize(("group", "preset"), list(_presets()))
def test_a_shipped_preset_is_taken_by_a_case_of_some_physics(
    group: PresetGroup, preset: str
) -> None:
    refusals = _refusals(group, preset)

    assert refusals is None, "\n".join(refusals or [])


def test_every_numeric_closure_the_test_covers_is_registered() -> None:
    assert set(NUMERIC_CLOSURES) <= set(CLOSURE_CONFIGS.models)


def test_every_group_the_test_covers_has_presets() -> None:
    for group in GROUPS.values():
        assert list(
            (Path(Project.current().configs) / group.directory).glob("*.yaml")
        ), group.directory

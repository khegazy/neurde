# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
What each LBM physics does with each physics component, held as a table.

`tests.support.conformance` crosses the five physics with every equilibrium, collision
(each with its method), shock viscosity, eddy closure, domain face, obstacle wall,
immersed-boundary mode and forcing law, one at a time, and says what a cell does: it rolls out, it is refused when
the run is built, or it fails late (while stepping), crashes, goes non-finite or does
nothing. The standard (`docs/notes/research/lbm_conformance_matrix.md`): a component the physics
cannot run is refused at build, with a message; nothing fails late, and nothing is
accepted and ignored.

`STEPS` is the cells that roll out and `FAILING` the ones that break the standard, each
under its cause; every other cell is refused. A change that makes a physics take a
component, or refuse one, edits `STEPS` in the same commit; a fix removes its cells from
`FAILING` (the xfail is strict, so a fixed cell fails until it is removed).
"""

from __future__ import annotations

import pytest
from tests.support.conformance import observe
from tests.support.conformance_cells import Cell, all_cells

ISSUE = "docs/notes/research/lbm_conformance_matrix.md"

LAYOUT = "the component assumes the population layout of another physics"
PARAMETER = "the component needs a physics parameter the physics lacks"
FIRST_STEP_CHECK = "the component refuses, but only when it first runs"
INERT = "the component is accepted and nothing reads it"

STEPS: dict[str, frozenset[str]] = {
    "acoustic": frozenset(
        {
            "case/as shipped",
            "equilibrium/F=entropic",
            "equilibrium/F=extended",
            "equilibrium/F=levermore_isothermal",
            "equilibrium/F=polynomial",
            "collision/bgk/bgk",
            "collision/entropic/numeric/newton",
            "collision/entropic/numeric/piecewise",
            "collision/entropic/numeric/entropy_limiter",
            "boundary/high=neuman",
            "boundary/high=convective_outflow",
            "boundary/high=riemann_outflow",
            "boundary/high=pressure_outlet",
            "boundary/high=wall",
            "boundary/high=convective_outflow+sponge",
            "boundary/high=pressure_outlet+sponge",
            "boundary/high=neuman+sponge",
            "obstacle/solid_wall",
            "obstacle/free_slip",
            "obstacle/bouzidi",
            "obstacle/interior=fixed_equilibrium",
            "obstacle/thermal=none",
            "obstacle/ladd_correction",
            "obstacle/type=fixed_equilibrium",
            "obstacle/RigidWall",
            "obstacle/RigidWall link_bounce_back",
            "obstacle/FixedEquilibriumRegion",
            "ibm/default",
            "ibm/interior=volume_forced",
            "ibm/interior=blanked",
            "ibm/transfer=onesided",
            "ibm/transfer=onesided_mls",
            "ibm/weight_calibration=reciprocal",
            "forcing/multipole_sources",
        }
    ),
    "compressible_fluids": frozenset(
        {
            "case/as shipped",
            "equilibrium/F=extended",
            "equilibrium/G=extended",
            "equilibrium/G=levermore",
            "collision/bgk/bgk",
            "collision/entropic/numeric/newton",
            "collision/entropic/numeric/piecewise",
            "collision/entropic/numeric/entropy_limiter",
            "collision/mrt/mrt",
            "collision/mrt/recursive_regularized",
            "collision/mrt/regularized",
            "shock/ducros_sensor",
            "shock/pressure_sensor",
            "boundary/high=neuman",
            "boundary/high=convective_outflow",
            "boundary/high=characteristic_outflow",
            "boundary/high=pressure_outlet",
            "boundary/high=robin",
            "boundary/high=convective_outflow+sponge",
            "boundary/high=pressure_outlet+sponge",
            "boundary/high=neuman+sponge",
            "obstacle/solid_wall",
            "obstacle/free_slip",
            "obstacle/bouzidi",
            "obstacle/interior=fixed_equilibrium",
            "obstacle/thermal=none",
            "obstacle/thermal=isothermal",
            "obstacle/thermal=adiabatic",
            "obstacle/thermal=robin",
            "obstacle/ladd_correction",
            "obstacle/thermal=robin, hotter than the fluid",
            "obstacle/type=fixed_equilibrium",
            "obstacle/RigidWall",
            "obstacle/RigidWall link_bounce_back",
            "obstacle/FixedEquilibriumRegion",
            "ibm/default",
            "ibm/interior=volume_forced",
            "ibm/interior=blanked",
            "ibm/thermal=t_passive",
            "ibm/thermal=isothermal",
            "ibm/thermal=hybrid_neumann",
            "ibm/thermal=hybrid_dirichlet",
            "ibm/transfer=onesided",
            "ibm/transfer=onesided_mls",
            "ibm/weight_calibration=reciprocal",
        }
    ),
    "mhd": frozenset(
        {
            "case/as shipped",
            "equilibrium/F=mhd_f",
            "equilibrium/Gmag=mhd_g",
            "collision/bgk/bgk",
            "collision/entropic/numeric/newton",
            "collision/entropic/numeric/piecewise",
            "collision/entropic/numeric/entropy_limiter",
            "collision/mrt/mrt",
            "collision/mrt/regularized",
            "boundary/high=neuman",
            "boundary/high=convective_outflow",
            "boundary/high=pressure_outlet",
            "boundary/high=convective_outflow+sponge",
            "boundary/high=pressure_outlet+sponge",
            "boundary/high=neuman+sponge",
            "boundary/low=inlet",
            "boundary/low=inlet mass=free",
            "obstacle/magnetic=conducting",
            "obstacle/magnetic=insulating",
            "obstacle/type=fixed_equilibrium",
            "obstacle/FixedEquilibriumRegion",
            "forcing/constant",
            "forcing/linear",
        }
    ),
    "shallow_water": frozenset(
        {
            "case/as shipped",
            "equilibrium/F=polynomial [swe]",
            "collision/bgk/bgk",
            "collision/entropic/numeric/newton",
            "collision/entropic/numeric/piecewise",
            "collision/entropic/numeric/entropy_limiter",
            "collision/kbc/numeric/closed_form",
            "collision/kbc/numeric/closed_form_central",
            "collision/mrt/mrt",
            "collision/mrt/recursive_regularized",
            "collision/mrt/regularized",
            "boundary/high=convective_outflow",
            "boundary/high=riemann_outflow",
            "boundary/high=pressure_outlet",
            "boundary/high=convective_outflow+sponge",
            "boundary/high=pressure_outlet+sponge",
            "boundary/low=inlet",
            "boundary/low=inlet mass=free",
            "obstacle/solid_wall",
            "obstacle/free_slip",
            "obstacle/thermal=none",
            "obstacle/ladd_correction",
            "forcing/constant",
            "forcing/linear",
        }
    ),
    "weakly_compressible": frozenset(
        {
            "case/as shipped",
            "equilibrium/F=entropic",
            "equilibrium/F=extended",
            "equilibrium/F=levermore_isothermal",
            "equilibrium/F=polynomial",
            "collision/bgk/bgk",
            "collision/entropic/numeric/newton",
            "collision/entropic/numeric/piecewise",
            "collision/entropic/numeric/entropy_limiter",
            "collision/kbc/numeric/closed_form",
            "collision/kbc/numeric/closed_form_central",
            "collision/mrt/mrt",
            "collision/mrt/hrr",
            "collision/mrt/recursive_regularized",
            "collision/mrt/regularized",
            "eddy/smagorinsky",
            "eddy/wale",
            "eddy/vreman",
            "eddy/dynamic_gradient_smagorinsky",
            "boundary/high=neuman",
            "boundary/high=convective_outflow",
            "boundary/high=riemann_outflow",
            "boundary/high=pressure_outlet",
            "boundary/high=wall",
            "boundary/high=convective_outflow+sponge",
            "boundary/high=pressure_outlet+sponge",
            "boundary/low=inlet",
            "boundary/low=inlet mass=free",
            "boundary/high=neuman+sponge",
            "obstacle/solid_wall",
            "obstacle/free_slip",
            "obstacle/bouzidi",
            "obstacle/interior=fixed_equilibrium",
            "obstacle/thermal=none",
            "obstacle/ladd_correction",
            "obstacle/type=fixed_equilibrium",
            "obstacle/RigidWall",
            "obstacle/RigidWall link_bounce_back",
            "obstacle/FixedEquilibriumRegion",
            "ibm/default",
            "ibm/interior=volume_forced",
            "ibm/interior=blanked",
            "ibm/transfer=onesided",
            "ibm/transfer=onesided_mls",
            "ibm/weight_calibration=reciprocal",
            "forcing/constant",
            "forcing/linear",
            "forcing/random_modes",
            "forcing/multipole_sources",
        }
    ),
}
"""The cells that roll out, by physics; the others that do not fail are refused."""

FAILING: dict[str, tuple[str, ...]] = {
    LAYOUT: ("weakly_compressible/equilibrium/F=levermore",),
    PARAMETER: ("acoustic/equilibrium/F=levermore",),
    FIRST_STEP_CHECK: (
        "compressible_fluids/boundary/low=inlet",
        "compressible_fluids/boundary/low=inlet mass=free",
        "acoustic/boundary/low=inlet",
        "acoustic/boundary/low=inlet mass=free",
    ),
}
"""The cells that fail late, crash, go non-finite or do nothing, by what the issue note
names as their cause."""


CELLS = all_cells()
CAUSE = {cell_id: cause for cause, ids in FAILING.items() for cell_id in ids}
BASELINE = {f"{physics}/{key}" for physics, keys in STEPS.items() for key in keys}


@pytest.mark.parametrize(
    "cell", [pytest.param(cell, id=cell.id) for cell in CELLS if cell.id not in CAUSE]
)
def test_a_component_the_physics_takes_runs_and_every_other_is_refused_at_build(
    cell: Cell,
) -> None:
    expected = "steps" if cell.id in BASELINE else "refused"

    outcome = observe(cell)

    assert outcome.kind == expected, f"{cell.id}: {outcome.kind} {outcome.message}"


@pytest.mark.parametrize(
    "cell",
    [
        pytest.param(
            cell,
            id=cell.id,
            marks=pytest.mark.xfail(strict=True, reason=f"{ISSUE}: {CAUSE[cell.id]}"),
        )
        for cell in CELLS
        if cell.id in CAUSE
    ],
)
def test_a_component_is_never_accepted_and_then_fails_late_or_does_nothing(
    cell: Cell,
) -> None:
    outcome = observe(cell)

    assert outcome.kind in ("steps", "refused"), (
        f"{cell.id}: {outcome.kind} {outcome.message}"
    )


def test_the_baseline_names_only_cells_that_exist_and_none_twice() -> None:
    ids = {cell.id for cell in CELLS}

    assert BASELINE <= ids
    assert set(CAUSE) <= ids
    assert not BASELINE & set(CAUSE)
    assert sum(len(cells) for cells in FAILING.values()) == len(CAUSE)

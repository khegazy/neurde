# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
`neurde/context/context.py`: the grid and the time axis in the case's units and the
solver's.

`NeurdeContext.to_solver_units` measures them in lattice units, which is where the
lattice clock's step comes from, and it must be exactly `1.0` whenever the time scale is
the temporal resolution -- every case today, and what lattice Boltzmann has always
assumed. `to_case_units` restores them as authored, exactly, from `SpatialGrid.case` and
`TimeAxis.case`.
"""

from __future__ import annotations

import math
from dataclasses import replace

import pytest
from hypothesis import given
from neurde.config.common.discretization import (
    DiscretizationConfig,
    SpatialDiscretizationConfig,
    TemporalDiscretizationConfig,
)
from neurde.grid import SpatialGrid, TimeAxis
from tests.support import strategies as st_k
from tests.support.assertions import RTOL
from tests.support.cases import MINIMAL_LBM_CASES, UNIT_VARIANTS, compose_case
from tests.support.contexts import case_context

CASES = [(case, variant) for case in MINIMAL_LBM_CASES for variant in UNIT_VARIANTS]


@pytest.mark.parametrize(("case", "variant"), CASES)
def test_the_lattice_frame_has_a_unit_step(case: str, variant: str) -> None:
    """`SI_scaled` authors `dt = 0.002 s`; in lattice units that is one step."""
    ctx = case_context(compose_case(case, UNIT_VARIANTS[variant]))
    ctx.to_solver_units()
    assert math.isclose(ctx.grid.dx, 1.0, rel_tol=RTOL)
    assert math.isclose(ctx.time.fixed_dt, 1.0, rel_tol=RTOL)


def test_the_run_length_is_measured_in_steps() -> None:
    """A run bounded by an end time needs that end time in lattice units."""
    ctx = case_context(compose_case("testing/minimal", UNIT_VARIANTS["SI_scaled"]))
    ctx.to_solver_units()
    authored, lattice = ctx.time.case, ctx.time
    assert authored.duration is not None and authored.dt is not None
    assert lattice.duration == pytest.approx(authored.duration / authored.dt)
    assert lattice.steps == authored.steps


def test_the_grid_counts_do_not_move() -> None:
    ctx = case_context(compose_case("testing/minimal", UNIT_VARIANTS["SI_scaled"]))
    ctx.to_solver_units()
    before, after = ctx.grid.case, ctx.grid
    assert after.counts == before.counts
    assert after.lengths == pytest.approx([n * 1.0 for n in before.counts])


def test_the_case_grid_and_time_come_back_exactly() -> None:
    """The authored ones are restored, not recomputed, and never moved meanwhile."""
    ctx = case_context(compose_case("testing/minimal", UNIT_VARIANTS["SI_scaled"]))
    grid, time = ctx.grid, ctx.time
    assert ctx.to_solver_units()
    assert ctx.grid.case is grid and ctx.time.case is time
    assert ctx.time.unit != time.unit
    ctx.to_case_units()
    assert ctx.grid is grid and ctx.time is time


@pytest.mark.property
@given(
    length=st_k.finite_floats(1e-3, 1e3),
    scale=st_k.finite_floats(1e-3, 1e3),
)
def test_a_length_is_restored_bit_exact(length: float, scale: float) -> None:
    """`(L / C_x) * C_x != L` for some lengths, which is why the restore is not a
    product."""
    ctx = case_context(compose_case("testing/minimal", UNIT_VARIANTS["lattice"]))
    config = DiscretizationConfig(
        spatial=SpatialDiscretizationConfig(grid=[3], length=[length]),
        temporal=TemporalDiscretizationConfig(grid=4, resolution=0.5),
    )
    grid = SpatialGrid.from_config(config)
    ctx.grid = grid
    ctx.time = TimeAxis.from_config(config)
    ctx.units.conversion = replace(ctx.units.conversion, C_x=scale, C_t=0.5)
    ctx.to_solver_units()
    ctx.to_case_units()
    assert ctx.grid.lengths == grid.lengths


def test_a_lattice_context_has_the_same_numbers_in_both_frames() -> None:
    ctx = case_context(compose_case("testing/minimal", UNIT_VARIANTS["lattice"]))
    authored = ctx.time.fixed_dt
    ctx.to_solver_units()
    assert ctx.time.fixed_dt == authored == 1.0

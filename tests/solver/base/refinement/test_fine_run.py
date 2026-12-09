# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
`neurde/solver/base/refinement/fine_run.py`: the run of a refined patch, derived from the
coarse run.

The fine level is the same fluid on the padded patch's cells, so what moves is the grid
and the length a Reynolds number is measured on (the coarse box's, which a patch's
domain is not).
"""

from __future__ import annotations

import pytest
from neurde.config.physics.weakly_compressible_isothermal_fluids import (
    WeaklyCompressibleParameters,
)
from neurde.config.run_models import NeurdeRunConfig
from neurde.grid.patch import Patch
from neurde.solver.base.refinement.fine_run import refined_run, uses_lattice_units
from tests.support.cases import compose_case
from tests.support.lbm_amr import BOX, CASE, CELL, LENGTH, PATCH, overrides


def reynolds_length(run_cfg: NeurdeRunConfig) -> float | None:
    parameters = run_cfg.case.physics.parameters
    assert isinstance(parameters, WeaklyCompressibleParameters)
    return parameters.reference.length


COARSE = (
    "++case.units.system=SI",
    "++case.units.characteristic_scales.density=1.2",
    "++case.units.characteristic_scales.temperature=300.0",
    "collision@case.collision=bgk",
    "++case.collision.stabilizer=null",
    "++case.physics.parameters.reynolds=100.0",
    f"++case.discretization.spatial={{grid: [{BOX}, {BOX}], resolution: {CELL}}}",
    "++case.discretization.temporal={grid: 30, resolution: 0.002}",
)
"""The coarse box, with no Reynolds length stated."""


def test_the_fine_run_is_the_coarse_one_on_the_padded_patch() -> None:
    coarse = compose_case(CASE, COARSE)
    by_hand = compose_case(CASE, overrides(PATCH.shape, CELL / PATCH.ratio, 0.001))

    fine = refined_run(coarse, PATCH, counted_in_cells=False)

    assert fine.case.discretization.spatial == by_hand.case.discretization.spatial
    assert fine.case.physics == by_hand.case.physics
    assert reynolds_length(fine) == pytest.approx(LENGTH)


def test_a_reynolds_length_the_case_states_is_kept() -> None:
    coarse = compose_case(
        CASE, (*COARSE, "++case.physics.parameters.reference.length=0.1")
    )

    fine = refined_run(coarse, PATCH, counted_in_cells=False)

    assert reynolds_length(fine) == 0.1


def test_the_coarse_run_is_left_as_it_was() -> None:
    coarse = compose_case(CASE, COARSE)
    before = coarse.model_copy(deep=True)

    refined_run(coarse, PATCH, counted_in_cells=False)

    assert coarse == before


def test_the_fine_run_is_not_refined_itself() -> None:
    coarse = compose_case(
        CASE,
        (*COARSE, "++case.refinement={lo: [8, 0], hi: [24, 32], ratio: 2}"),
    )

    assert coarse.case.refinement is not None
    assert refined_run(coarse, PATCH, counted_in_cells=False).case.refinement is None


def test_a_patch_of_another_dimension_is_refused() -> None:
    coarse = compose_case(CASE, COARSE)

    with pytest.raises(ValueError, match="dimensions"):
        refined_run(
            coarse,
            Patch(lo=(8,), hi=(24,), ratio=2, ghost=2),
            counted_in_cells=False,
        )


LATTICE = (
    "++case.discretization.spatial={grid: [32, 32], resolution: 1.0}",
    "++case.discretization.temporal={grid: 30, resolution: 1.0}",
    "++case.physics.parameters.reynolds=100.0",
)
"""The coarse box under ``units: lattice``: its numbers are the lattice's, a cell and a
step are 1."""


def test_under_lattice_units_the_patch_is_counted_in_its_own_cells() -> None:
    coarse = compose_case(CASE, LATTICE)

    fine = refined_run(coarse, PATCH, counted_in_cells=True)

    spatial = fine.case.discretization.spatial
    assert uses_lattice_units(coarse)
    assert spatial.grid == list(PATCH.shape)
    assert spatial.resolution == 1.0
    assert spatial.length == [float(n) for n in PATCH.shape]
    # the box's 32 coarse cells are 64 of the patch's
    assert reynolds_length(fine) == 32 * PATCH.ratio


def test_a_stated_reynolds_length_is_rescaled_to_the_patches_cells_under_lattice_units() -> (
    None
):
    coarse = compose_case(
        CASE, (*LATTICE, "++case.physics.parameters.reference.length=10")
    )

    assert (
        reynolds_length(refined_run(coarse, PATCH, counted_in_cells=True))
        == 10 * PATCH.ratio
    )


def test_a_physical_unit_system_is_not_lattice() -> None:
    assert not uses_lattice_units(compose_case(CASE, COARSE))


def test_a_physical_cell_is_not_counted_in_cells_even_in_a_lattice_run() -> None:
    """A family that does not step on lattice numbers (the finite-volume one) keeps the
    patch's cell a ratio-th of the coarse one under ``units: lattice`` too."""
    coarse = compose_case(
        CASE,
        (
            "++case.discretization.spatial={grid: [32, 32], resolution: 2.0}",
            "++case.discretization.temporal={grid: 30, resolution: 1.0}",
            "++case.physics.parameters.reynolds=100.0",
        ),
    )

    fine = refined_run(coarse, PATCH, counted_in_cells=False)

    assert fine.case.discretization.spatial.resolution == 1.0
    assert reynolds_length(fine) == 64.0

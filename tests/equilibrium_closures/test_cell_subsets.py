# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
An equilibrium asked for a set of cells (`BaseEquilibrium.at_cells`): the cells of an
obstacle's interior or the fluid nodes along its wall, a percent of the grid, solved
without solving the grid.

The reference is what the solve was before: the whole grid, with only the asked-for cells
allowed to update the region's warm start (`BaseEquilibrium.solve_learning_only_inside`). A cell's
Newton solve does not see its neighbours, so the two agree to roundoff, and so do the
multipliers they leave behind on the cells.
"""

from __future__ import annotations

from typing import Any

import pytest
import torch
from neurde.equilibrium_closures.base_equilibrium import BaseEquilibrium
from neurde.equilibrium_closures.numeric.levermore import Levermore
from neurde.fields import Fields
from neurde.simulation.access import kinetic_solver_of
from neurde.utils.cell_set import CellSet, gather_cells
from neurde.utils.newton.warm_start import BULK, LambdaWarmStart
from tests.support.contexts import patch_parameter
from tests.support.ibm import varied_lattice_fields
from tests.support.obstacles import cylinder
from tests.support.solvers import fresh_solver_for, learned_closure_for

GRID = (16, 16)
DT = torch.float64


def _equilibrium(label: str) -> BaseEquilibrium[Any]:
    solver = fresh_solver_for(
        "testing/minimal_compressible", "case.discretization.spatial.grid=[16,16]"
    )
    return kinetic_solver_of(solver).equilibria[label]


def _cells() -> CellSet:
    return CellSet.from_mask(cylinder([8, 8], 3, grid=GRID).mask)


def _on_the_grid(
    equilibrium: BaseEquilibrium[Any], fields: Fields, cells: CellSet
) -> torch.Tensor:
    """The solve as it was: the whole grid, the cells' multipliers kept."""
    sub = Fields.ephemeral(
        dists={}, mesoscopic={}, observables=dict(fields.observables), like=fields
    )
    equilibrium.solve_learning_only_inside(
        cells.mask, lambda: equilibrium(sub), region=BULK
    )
    return cells.read(sub.dists[equilibrium.equilibrium_key])


@pytest.mark.parametrize("label", ["G", "F"])
def test_cells_solved_alone_are_the_same_cells_of_a_solve_on_the_grid(
    label: str,
) -> None:
    alone, on_grid = _equilibrium(label), _equilibrium(label)
    cells = _cells()

    for seed in (0, 1):  # the second solve starts from the multipliers the first left
        fields = varied_lattice_fields(GRID, seed=seed)
        got = alone.at_cells(fields.observables, cells, like=fields, context="test")
        expected = _on_the_grid(on_grid, fields, cells)

        torch.testing.assert_close(got, expected, rtol=1e-11, atol=1e-13)
    if isinstance(alone, Levermore):
        for found, wanted in (
            (alone.warm_start(BULK).lambdas, on_grid.warm_start(BULK).lambdas),
            (
                alone.warm_start(BULK).lambdas_converged_mask,
                on_grid.warm_start(BULK).lambdas_converged_mask,
            ),
        ):
            assert found is not None and wanted is not None
            torch.testing.assert_close(
                gather_cells(found, cells.index),
                gather_cells(wanted, cells.index),
                rtol=1e-11,
                atol=1e-13,
            )


def test_an_equilibrium_fixed_by_prescribed_observables_is_solved_once_per_prescription() -> (
    None
):
    equilibrium = _equilibrium("G")
    equilibrium.context.to_solver_units()  # as inside a step: no model's bracket swaps the parameters
    cells = _cells()
    observables = ("density", "velocity", "temperature")
    first = varied_lattice_fields(GRID, seed=0)
    second = varied_lattice_fields(GRID, seed=1)

    def ask(fields: Fields, *, given: tuple[str, ...], key: object) -> torch.Tensor:
        return equilibrium.at_cells(
            fields.observables, cells, like=fields, given=given, key=key, context="test"
        )

    held = ask(first, given=observables, key="free stream")
    # the observables differ, but the caller says they are the numbers it prescribed
    assert ask(second, given=observables, key="free stream") is held
    # another prescription is another solve
    moved = ask(second, given=observables, key="another stream")
    torch.testing.assert_close(
        moved, ask(second, given=(), key=None), rtol=1e-11, atol=1e-13
    )
    assert not torch.allclose(moved, held)
    # an observable the caller leaves to the cells is not fixed by what it prescribed
    unheld = ask(second, given=("density",), key="free stream")
    torch.testing.assert_close(
        unheld, ask(second, given=(), key=None), rtol=1e-11, atol=1e-13
    )
    held = ask(second, given=observables, key="free stream")
    # a driven parameter or another set of cells is not the same solve
    patch_parameter(equilibrium.context, ("specific_heat_ratio",), 1.3)
    assert ask(second, given=observables, key="free stream") is not held
    held = ask(second, given=observables, key="free stream")
    assert (
        equilibrium.at_cells(
            second.observables,
            CellSet.from_mask(cells.mask),
            like=second,
            given=observables,
            key="free stream",
            context="test",
        )
        is not held
    )
    # and a new rollout starts without the memory of the last
    equilibrium.reset_state()
    assert ask(second, given=observables, key="free stream") is not held


CLOSURES = [
    pytest.param("testing/minimal_compressible", "F", "levermore", id="levermore-F"),
    pytest.param("testing/minimal_compressible", "G", "levermore", id="levermore-G"),
    pytest.param("flow_around_objects/cylinder", "F", "extended", id="extended-F"),
    pytest.param("flow_around_objects/cylinder", "G", "extended", id="extended-G"),
    pytest.param("acoustic/dipole", "F", "entropic", id="entropic"),
    pytest.param("acoustic/mvp", "F", "polynomial", id="polynomial"),
    pytest.param(
        "acoustic/mvp-source-absorbing", "F", "levermore_isothermal", id="isothermal"
    ),
    pytest.param("shallow_water/bump", "F", "polynomial", id="polynomial-swe"),
    pytest.param("mhd/orszag_tang_vortex", "F", "mhd_f", id="mhd-F"),
    pytest.param("mhd/orszag_tang_vortex", "Gmag", "mhd_g", id="mhd-Gmag"),
]
"""Each closure of the registry that is a function of a cell's observables, with a case that
configures it."""


def _varied_observables(case: str, seed: int) -> Fields:
    """Observables that differ from cell to cell, with the fields the case's physics adds."""
    fields = varied_lattice_fields(GRID, seed=seed)
    generator = torch.Generator().manual_seed(seed + 100)
    observables = fields.observables
    if case.startswith("mhd/"):
        observables["magnetic_field"] = 0.1 * torch.randn(
            1, 2, *GRID, generator=generator, dtype=DT
        )
    if case.startswith("shallow_water/"):
        observables["height"] = 1.0 + 0.2 * torch.rand(
            1, 1, *GRID, generator=generator, dtype=DT
        )
    return fields


@pytest.mark.parametrize(("case", "label", "closure"), CLOSURES)
def test_every_cell_local_closure_gives_on_its_cells_what_the_grid_gives_there(
    case: str, label: str, closure: str
) -> None:
    """Each closure that says its value in a cell is a function of that cell's observables is
    asked on the cells only, and agrees with the solve on the grid."""
    grid = "case.discretization.spatial.grid=[16,16]"
    alone = kinetic_solver_of(fresh_solver_for(case, grid)).equilibria[label]
    on_grid = kinetic_solver_of(fresh_solver_for(case, grid)).equilibria[label]
    cells = _cells()
    assert alone.cell_local and alone.context.grid.link_frame.has_unit_links

    for seed in (0, 1):
        fields = _varied_observables(case, seed)
        got = alone.at_cells(fields.observables, cells, like=fields, context="test")
        expected = _on_the_grid(on_grid, fields, cells)

        assert got.shape == expected.shape
        torch.testing.assert_close(got, expected, rtol=1e-11, atol=1e-13)


def test_only_the_asked_for_cells_learn_the_warm_start() -> None:
    equilibrium = _equilibrium("G")
    cells = _cells()
    learned = varied_lattice_fields(GRID, seed=0)
    sub = Fields.ephemeral(
        dists={}, mesoscopic={}, observables=dict(learned.observables), like=learned
    )
    equilibrium(sub)  # the bulk solve fills the region on every cell
    before = equilibrium.warm_start(BULK).clone()
    assert before.lambdas is not None

    fields = varied_lattice_fields(GRID, seed=1)
    equilibrium.at_cells(fields.observables, cells, like=fields, context="test")

    after = equilibrium.warm_start(BULK)
    assert after.lambdas is not None
    outside = ~cells.mask
    assert torch.equal(after.lambdas[:, :, outside], before.lambdas[:, :, outside])
    assert not torch.equal(
        after.lambdas[:, :, cells.mask], before.lambdas[:, :, cells.mask]
    )


def test_a_region_that_held_nothing_marks_the_cells_it_did_not_solve_unconverged() -> (
    None
):
    """The next solve starts those from its own guess, not from zeros it never found."""
    equilibrium = _equilibrium("G")
    cells = _cells()
    fields = varied_lattice_fields(GRID, seed=0)

    equilibrium.at_cells(fields.observables, cells, like=fields, context="test")

    converged = equilibrium.warm_start(BULK).lambdas_converged_mask
    assert converged is not None
    assert bool(converged[:, :, cells.mask].all())
    assert not bool(converged[:, :, ~cells.mask].any())


def test_a_learned_equilibrium_that_reads_neighbours_is_solved_on_the_grid_and_read_on_the_cells() -> (
    None
):
    """A convolution reads the neighbours of a cell, so the equilibrium is not asked for
    the cells alone."""
    learned = learned_closure_for(
        "testing/minimal_compressible",
        "~model.equilibrium_closure.G.method",
        "+model.equilibrium_closure.G.method.type=cnn_lambda",
        "+model.equilibrium_closure.G.method.activation=relu",
        "+model.equilibrium_closure.G.method.coeff_conv_layers=[-1,8,6]",
        "+model.equilibrium_closure.G.method.coeff_kernels=3",
        "+model.equilibrium_closure.G.method.basis_layers=[2,8,6]",
        population="G",
        grid=GRID,
    )
    cells = _cells()
    fields = varied_lattice_fields(GRID, seed=0)
    sub = Fields.ephemeral(
        dists={}, mesoscopic={}, observables=dict(fields.observables), like=fields
    )
    learned(sub)

    got = learned.at_cells(fields.observables, cells, like=fields, context="test")

    assert not learned.cell_local
    torch.testing.assert_close(
        got, gather_cells(sub.dists[learned.equilibrium_key], cells.index)
    )


def test_a_cell_set_is_its_mask_and_cuts_the_grid_fields_only() -> None:
    mask = cylinder([8, 8], 3, grid=GRID).mask
    cells = CellSet.from_mask(mask)
    scalar_temperature = torch.full((1, 1, 1, 1), 0.2, dtype=DT)
    field = torch.arange(2 * 256, dtype=DT).reshape(1, 2, *GRID)

    cut = cells.gather_observables(
        {"velocity": field, "temperature": scalar_temperature}
    )

    assert torch.equal(cells.mask, mask)
    assert cut["velocity"].shape == (1, 2, cells.index.numel(), 1)
    assert torch.equal(cut["velocity"][0, :, :, 0], field[0][:, mask])
    assert cut["temperature"] is scalar_temperature


def test_a_carry_cut_to_cells_and_written_back_is_unchanged() -> None:
    cells = _cells()
    carry = LambdaWarmStart(
        lambdas=torch.randn(1, 3, *GRID, dtype=DT),
        lambdas_converged_mask=torch.rand(1, 1, *GRID, dtype=DT) > 0.5,
    )

    restored = carry.with_cells_from(cells, carry.at_cells(cells))

    assert carry.lambdas is not None and restored.lambdas is not None
    assert carry.lambdas_converged_mask is not None
    assert restored.lambdas_converged_mask is not None
    assert torch.equal(restored.lambdas, carry.lambdas)
    assert torch.equal(restored.lambdas_converged_mask, carry.lambdas_converged_mask)


def test_a_carry_made_on_another_grid_is_not_read_by_a_solve_on_cells() -> None:
    """
    A carry holds the multipliers of one grid.

    On another grid they start cold.
    """
    cells = _cells()
    other = (8, 8)
    carry = LambdaWarmStart(
        lambdas=torch.randn(1, 3, *other, dtype=DT),
        lambdas_converged_mask=torch.ones(1, 1, *other, dtype=torch.bool),
    )
    solved = LambdaWarmStart(
        lambdas=torch.randn(1, 3, cells.index.numel(), 1, dtype=DT),
        lambdas_converged_mask=torch.ones(
            1, 1, cells.index.numel(), 1, dtype=torch.bool
        ),
    )

    assert carry.at_cells(cells).is_empty()
    written = carry.with_cells_from(cells, solved)

    assert written.lambdas is not None and written.lambdas_converged_mask is not None
    assert tuple(written.lambdas.shape) == (1, 3, *GRID)
    assert tuple(written.lambdas_converged_mask.shape) == (1, 1, *GRID)


def test_the_zeroth_moment_of_the_levermore_g_is_the_sum_of_its_channels() -> None:
    """
    Read off the observables, it is what the solve's channels sum to: the zeroth multiplier
    is fixed so that they do.

    (``F`` takes the default, which sums the
    solve.)
    """
    cells = _cells()
    fields = varied_lattice_fields(GRID, seed=3)
    for label in ("G", "F"):
        equilibrium = _equilibrium(label)
        solved = equilibrium.at_cells(
            fields.observables, cells, like=fields, context="test"
        ).sum(dim=1, keepdim=True)

        got = equilibrium.zeroth_moment_at_cells(
            fields.observables, cells, like=fields, context="test"
        )

        torch.testing.assert_close(got, solved, rtol=1e-11, atol=1e-13)

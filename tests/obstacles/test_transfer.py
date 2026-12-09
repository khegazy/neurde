# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""The cells a moving obstacle passes (`neurde/obstacles/transfer.py`)."""

from __future__ import annotations

import pytest
import torch
from neurde.obstacles.transfer import CellTransfer


def line(solid: str) -> torch.Tensor:
    """A row of cells from a string: ``#`` solid, ``.`` fluid."""
    return torch.tensor([c == "#" for c in solid])


def test_an_uncovered_cell_takes_the_state_of_the_fluid_beside_it() -> None:
    transfer = CellTransfer.from_solids(line("##...."), line("#....."))
    x = torch.tensor([9.0, 7.0, 3.0, 4.0, 5.0, 6.0], dtype=torch.float64)

    out = transfer.extend(x)

    torch.testing.assert_close(
        out, torch.tensor([9.0, 3.0, 3.0, 4.0, 5.0, 6.0]).double()
    )


def test_an_uncovered_cell_between_two_fluid_cells_takes_their_mean() -> None:
    transfer = CellTransfer.from_solids(line(".#."), line("..."))
    x = torch.tensor([2.0, 100.0, 6.0], dtype=torch.float64)

    torch.testing.assert_close(
        transfer.extend(x), torch.tensor([2.0, 4.0, 6.0]).double()
    )


def test_a_patch_the_wall_uncovered_is_filled_from_the_fluid_inwards() -> None:
    transfer = CellTransfer.from_solids(line("###..."), line("#....."))
    x = torch.tensor([9.0, 8.0, 7.0, 3.0, 4.0, 5.0], dtype=torch.float64)

    out = transfer.extend(x)

    torch.testing.assert_close(
        out, torch.tensor([9.0, 3.0, 3.0, 3.0, 4.0, 5.0]).double()
    )


def test_a_covered_cell_is_dropped_and_the_fluid_is_not_touched() -> None:
    transfer = CellTransfer.from_solids(line("#....."), line("##...."))
    x = torch.tensor([9.0, 3.0, 3.0, 4.0, 5.0, 6.0], dtype=torch.float64)

    torch.testing.assert_close(transfer.extend(x), x)


def test_an_uncovered_cell_with_no_path_to_the_fluid_keeps_what_it_held() -> None:
    transfer = CellTransfer(
        covered=line("......"),
        uncovered=line("..#..."),
        donors=line("#....#"),
    )
    x = torch.arange(6, dtype=torch.float64)

    torch.testing.assert_close(transfer.extend(x), x)


def test_the_cells_of_a_state_are_filled_along_every_channel() -> None:
    """A state ``(C, *spatial)`` is filled cell by cell on its trailing axes (the row is
    periodic: the cell is between the two ends)."""
    transfer = CellTransfer.from_solids(line("#..."), line("...."))
    x = torch.tensor([[0.0, 1.0, 2.0, 3.0], [0.0, 10.0, 20.0, 30.0]]).double()

    out = transfer.extend(x)

    torch.testing.assert_close(out[:, 0], torch.tensor([2.0, 20.0]).double())


def total(x: torch.Tensor, cells: torch.Tensor) -> float:
    return float(x[..., cells].sum())


def test_the_gas_of_a_covered_cell_goes_to_the_fluid_beside_it() -> None:
    transfer = CellTransfer.from_solids(line("#....."), line("##...."))
    x = torch.tensor([9.0, 5.0, 3.0, 1.0, 2.0, 4.0], dtype=torch.float64)

    out = transfer.hand_over(x)

    assert total(out, transfer.donors) == total(x, transfer.donors) + 5.0
    torch.testing.assert_close(out[~transfer.donors & ~transfer.covered], x[:1])


def test_the_gas_of_a_patch_the_wall_covered_reaches_the_fluid_through_it() -> None:
    """Two cells deep, only the nearer beside the fluid: the farther passes its gas to
    the nearer, which passes it on, so none is left in the patch."""
    transfer = CellTransfer.from_solids(line("#....."), line("###..."))
    x = torch.tensor([9.0, 5.0, 7.0, 1.0, 2.0, 4.0], dtype=torch.float64)

    out = transfer.hand_over(x)

    assert total(out, transfer.donors) == total(x, transfer.donors) + 5.0 + 7.0


def test_a_covered_cell_with_no_path_to_the_fluid_is_refused() -> None:
    transfer = CellTransfer.from_solids(line("#.#..."), line("###..."))

    with pytest.raises(ValueError, match="no path to the fluid"):
        transfer.hand_over(torch.ones(6, dtype=torch.float64))


def test_the_gas_of_every_channel_is_conserved_on_a_grid_in_two_dimensions() -> None:
    """A wall that advances across a 2-D grid, a corner included: the mass, the momentum
    and the energy of the cells it covers end in the fluid that stays."""
    old = torch.zeros(8, 8, dtype=torch.bool)
    old[:2] = True
    new = old.clone()
    new[2, :5] = True
    new[3, 1] = True
    transfer = CellTransfer.from_solids(old, new)
    generator = torch.Generator().manual_seed(0)
    x = torch.rand(3, 8, 8, generator=generator, dtype=torch.float64)

    out = transfer.hand_over(x)

    for channel in range(3):
        torch.testing.assert_close(
            out[channel][transfer.donors].sum(),
            x[channel][transfer.donors].sum() + x[channel][transfer.covered].sum(),
        )


def test_an_uncovered_cell_is_filled_from_the_fluid_without_making_gas() -> None:
    """The fluid next to a cell the wall uncovered shares what it holds with it: what the
    fluid held is what the fluid and the uncovered cells hold after."""
    transfer = CellTransfer.from_solids(line("###..."), line("#....."))
    x = torch.tensor([9.0, 5.0, 7.0, 6.0, 2.0, 4.0], dtype=torch.float64)

    out = transfer.spread(x)

    held = transfer.donors | transfer.uncovered
    assert total(out, held) == total(x, transfer.donors)
    torch.testing.assert_close(out[:1], x[:1])
    assert float(out[transfer.uncovered].min()) > 0.0


def test_the_gas_of_a_grid_is_conserved_when_a_wall_retreats_across_it() -> None:
    old = torch.zeros(8, 8, dtype=torch.bool)
    old[:4] = True
    new = old.clone()
    new[2:4, 1:6] = False
    transfer = CellTransfer.from_solids(old, new)
    generator = torch.Generator().manual_seed(1)
    x = torch.rand(2, 8, 8, generator=generator, dtype=torch.float64)

    out = transfer.spread(x)

    held = transfer.donors | transfer.uncovered
    for channel in range(2):
        torch.testing.assert_close(
            out[channel][held].sum(), x[channel][transfer.donors].sum()
        )

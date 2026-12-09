# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The coordinates in which a level's populations move between levels.

The file holds the ``TransferSpace`` protocol and its implementation, ``PopulationSpace``.
It is separate from ``hierarchy.py``, which imports it, because the transfers and the flux
register stay independent of what a coordinate is. They call the encoders of the space and
never read a population directly.

A transfer (restriction, prolongation, the flux register) is linear in what a cell holds.
It is written once over *coordinates* of the populations. In the fixed gauge every cell holds
its populations in the lattice's own frame, so the coordinates are the populations
themselves (:class:`PopulationSpace`).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Protocol

import torch

if TYPE_CHECKING:
    from neurde.fields import Fields
    from neurde.solver.finite_volume.solver import FiniteVolumeSolver

Tensor = torch.Tensor


class TransferSpace(Protocol):
    """The coordinates one level's populations are transferred in."""

    def encode(self, fields: Fields) -> dict[str, Tensor]:
        """
        Take the populations of *fields* to coordinates.

        Args:
            fields: A level's carrier.

        Returns:
            The coordinates by population label, ``(B, M, *cells)``.
        """
        ...

    def encode_flux(self, label: str, flux: Tensor) -> Tensor:
        """
        Take a flux of one population to coordinates.

        Args:
            label: The population label.
            flux: The flux of the population.

        Returns:
            The coordinates of the flux.
        """
        ...

    def decode(
        self,
        fields: Fields,
        coordinates: dict[str, Tensor],
        cells: Tensor | None,
    ) -> None:
        """
        Put *coordinates* into the *cells* of *fields*.

        The other cells stay as they are.

        Args:
            fields: The carrier to update in place.
            coordinates: The coordinates by population label.
            cells: A boolean mask over the cells. ``None`` selects all of them.
        """
        ...


class PopulationSpace:
    """
    The coordinates are the populations themselves, as in the fixed gauge.

    Args:
        solver: The solver of the level.
    """

    def __init__(self, solver: FiniteVolumeSolver) -> None:
        self.labels = tuple(solver.kinetics.populations.labels)

    def encode(self, fields: Fields) -> dict[str, Tensor]:
        """
        Return the populations of *fields* by label.

        Args:
            fields: A level's carrier.

        Returns:
            The populations by label, ``(B, M, *cells)``.
        """
        return {label: fields.dists[label] for label in self.labels}

    def encode_flux(self, label: str, flux: Tensor) -> Tensor:
        """
        Return the flux unchanged.

        Args:
            label: The population label. Unused.
            flux: The flux of the population.

        Returns:
            *flux*.
        """
        del label
        return flux

    def decode(
        self,
        fields: Fields,
        coordinates: dict[str, Tensor],
        cells: Tensor | None,
    ) -> None:
        """
        Write the coordinates into the populations of the selected cells.

        Args:
            fields: The carrier to update in place.
            coordinates: The populations by label.
            cells: A boolean mask over the cells. ``None`` selects all of them.
        """
        for label in self.labels:
            fields.dists[label] = (
                coordinates[label]
                if cells is None
                else torch.where(cells, coordinates[label], fields.dists[label])
            )

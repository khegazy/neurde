# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The warm start of a maximum-entropy solve.

The module records where the solve starts from, kept by the equilibrium that solves. The
Levermore and maxent equilibria and the obstacle code share the carrier. None of them
owns it, so it sits in ``neurde.utils.newton``.

A Levermore or maxent equilibrium finds Lagrange multipliers by Newton iteration.
Starting the next step from the multipliers that the last one converged to is much
cheaper than starting cold, so the equilibrium keeps them.

This is private state by the rule the carriers run on. The equilibrium produces
``{label}eq`` and hands that back, and nobody outside asks for the multipliers. So the
state carries no unit. ``forward`` opens the unit bracket before ``equilibrium`` runs.
The multipliers are made, read and replaced in the frame of the equilibrium and never
cross another.

A solve happens in more than one place, and the places need different starting points.
They are the bulk cells, an inlet face and an obstacle wall. Those are *regions*, named
by the caller, and each keeps its own.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

import torch

from neurde.utils.cell_set import CellSet, scatter_cells, write_masked_cells
from neurde.utils.tensor import clone_optional_tensor

Tensor = torch.Tensor

BULK = "bulk"
"""The region a solve is in when the caller does not say otherwise."""


@dataclass(slots=True)
class LambdaWarmStart:
    """
    The multipliers that the last solve of one region converged to.

    ``lambdas_converged_mask`` is per cell, because only the cells that converged are
    worth starting from. The rest take the analytic guess
    (:func:`~neurde.equilibrium_closures.numeric.maxent_solve.maxent_merge_warm_start_lambdas`).

    Args:
        lambdas: The Lagrange multipliers, shape ``(B, constraints, *spatial)``.
            ``None`` when the carry holds none.
        lambdas_converged_mask: Per-cell mask, shape ``(B, 1, *spatial)``, of the cells
            whose solve converged. ``None`` when the carry holds none.
    """

    lambdas: Tensor | None = None
    lambdas_converged_mask: Tensor | None = None

    def clone(self) -> LambdaWarmStart:
        """
        Return a copy of the carry with cloned tensors.

        Returns:
            The new carry.
        """
        return LambdaWarmStart(
            lambdas=clone_optional_tensor(self.lambdas),
            lambdas_converged_mask=clone_optional_tensor(self.lambdas_converged_mask),
        )

    def is_empty(self) -> bool:
        """
        Tell whether the carry holds nothing.

        Returns:
            True when both the multipliers and the mask are ``None``.
        """
        return self.lambdas is None and self.lambdas_converged_mask is None

    def to_checkpoint(self) -> dict[str, Any]:
        """
        Return the tensors of the carry as a checkpoint dict.

        Returns:
            A dict with the key ``lambdas`` and the key ``lambdas_converged_mask`` for
            each of them that is not ``None``.
        """
        out: dict[str, Any] = {}
        if self.lambdas is not None:
            out["lambdas"] = self.lambdas
        if self.lambdas_converged_mask is not None:
            out["lambdas_converged_mask"] = self.lambdas_converged_mask
        return out

    @classmethod
    def from_checkpoint(
        cls, raw: Mapping[str, Any] | LambdaWarmStart | None
    ) -> LambdaWarmStart:
        """
        Build a carry from a checkpoint entry.

        Args:
            raw: A mapping made by :meth:`to_checkpoint`, a carry, or ``None``.

        Returns:
            A clone when *raw* is a carry. An empty carry when *raw* is ``None`` or not
            a mapping. Otherwise a carry that holds the entries of the mapping.
        """
        if raw is None:
            return cls()
        if isinstance(raw, LambdaWarmStart):
            return raw.clone()
        if not isinstance(raw, Mapping):
            return cls()
        return cls(
            lambdas=raw.get("lambdas"),
            lambdas_converged_mask=raw.get("lambdas_converged_mask"),
        )

    def fits(self, batch: int, spatial_shape: tuple[int, ...]) -> bool:
        """
        Tell whether the carry was made on a grid of the given shape.

        A carry is a guess for one grid. On another grid its cells mean nothing, so a
        solve must not read it.

        Args:
            batch: The batch size of the solve.
            spatial_shape: The spatial shape of the grid of the solve.

        Returns:
            True when the multipliers and the mask both have the batch size and the
            spatial shape. False when either has another shape or the carry is empty.
        """
        return (
            self.lambdas is not None
            and self.lambdas_converged_mask is not None
            and _on_grid(self.lambdas, batch, spatial_shape)
            and _on_grid(self.lambdas_converged_mask, batch, spatial_shape)
        )

    def at_cells(self, cells: CellSet) -> LambdaWarmStart:
        """
        Return the part of the carry on some cells, in the compact layout.

        The compact layout is the one that a solve on the cells reads. A carry made on
        another grid than the one of *cells* gives an empty carry, which starts cold.

        Args:
            cells: The cell set.

        Returns:
            A new carry with the multipliers and the mask gathered on *cells*.
        """
        for held in (self.lambdas, self.lambdas_converged_mask):
            if held is not None and not _on_grid(held, None, cells.spatial_shape):
                return LambdaWarmStart()
        return LambdaWarmStart(
            lambdas=None if self.lambdas is None else cells.gather(self.lambdas),
            lambdas_converged_mask=None
            if self.lambdas_converged_mask is None
            else cells.gather(self.lambdas_converged_mask),
        )

    def with_cells_from(
        self, cells: CellSet, solved: LambdaWarmStart
    ) -> LambdaWarmStart:
        """
        Return the carry with the cells replaced by the result of a solve on them.

        A carry that held nothing keeps what *solved* found on the cells. It marks the
        rest as unconverged, which makes the next solve start them from its guess. A
        carry made on another grid or batch size holds nothing for this purpose.

        Args:
            cells: The cells the solve ran on.
            solved: The carry of the solve on *cells*, in the compact layout.

        Returns:
            The updated carry, or this carry itself when *solved* holds nothing.
        """
        if solved.lambdas is None or solved.lambdas_converged_mask is None:
            return self
        batch, constraints = solved.lambdas.shape[:2]
        shape = (batch, constraints, *cells.spatial_shape)
        lambdas = self.lambdas
        if lambdas is None or tuple(lambdas.shape) != shape:
            lambdas = solved.lambdas.new_zeros(shape)
        converged = self.lambdas_converged_mask
        if converged is None or tuple(converged.shape) != (batch, 1, *shape[2:]):
            converged = solved.lambdas_converged_mask.new_zeros((batch, 1, *shape[2:]))
        return LambdaWarmStart(
            lambdas=scatter_cells(
                lambdas, cells.index, solved.lambdas.reshape(batch, constraints, -1)
            ),
            lambdas_converged_mask=scatter_cells(
                converged,
                cells.index,
                solved.lambdas_converged_mask.reshape(batch, 1, -1),
            ),
        )

    def localize(self, fn: Callable[[Tensor], Tensor]) -> None:
        """
        Slice the carry to the sub-domain of this rank, in place.

        Args:
            fn: Function that slices one tensor. The method applies it to each tensor of
                the carry.
        """
        if isinstance(self.lambdas, Tensor):
            self.lambdas = fn(self.lambdas)
        if isinstance(self.lambdas_converged_mask, Tensor):
            self.lambdas_converged_mask = fn(self.lambdas_converged_mask)


def merge_warm_start_in_mask(
    mask: Tensor,
    outside: LambdaWarmStart,
    inside: LambdaWarmStart,
) -> LambdaWarmStart:
    """
    Merge two carries, taking one under a mask and the other elsewhere.

    An obstacle refill solves the whole grid for vectorization, but only the cells it
    just uncovered learned anything worth keeping. Everywhere else the existing
    multipliers of the interior are the better guess. Overwriting them with a solve that
    was not about those cells throws away the work of a step.

    Args:
        mask: Boolean spatial mask of the cells to take from *inside*.
        outside: The carry that supplies the cells outside the mask.
        inside: The carry that supplies the cells under the mask.

    Returns:
        A new carry.
    """
    merged = inside.clone()
    if (
        inside.lambdas is not None
        and outside.lambdas is not None
        and outside.lambdas.shape == inside.lambdas.shape
    ):
        merged.lambdas = write_masked_cells(outside.lambdas, mask, inside.lambdas)
    if (
        inside.lambdas_converged_mask is not None
        and outside.lambdas_converged_mask is not None
        and outside.lambdas_converged_mask.shape == inside.lambdas_converged_mask.shape
    ):
        merged.lambdas_converged_mask = write_masked_cells(
            outside.lambdas_converged_mask, mask, inside.lambdas_converged_mask
        )
    return merged


def _on_grid(held: Tensor, batch: int | None, spatial_shape: tuple[int, ...]) -> bool:
    """
    Tell whether a stored field has the batch size and the spatial shape of a grid.

    Args:
        held: A stored field of shape ``(B, C, *spatial)``.
        batch: The batch size to match. ``None`` accepts any.
        spatial_shape: The spatial shape to match.

    Returns:
        True when the field matches.
    """
    return tuple(held.shape[2:]) == tuple(spatial_shape) and (
        batch is None or held.shape[0] == batch
    )


__all__ = [
    "BULK",
    "LambdaWarmStart",
    "merge_warm_start_in_mask",
]

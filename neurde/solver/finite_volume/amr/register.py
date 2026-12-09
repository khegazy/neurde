# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The flux register that keeps a coarse level and a fine patch of it conservative.

``FluxRegister`` holds the fluxes through the faces that the coarse level shares with a
:class:`~neurde.grid.patch.Patch`. It is a separate file because it needs only the patch
and the fluxes, not a solver. ``FiniteVolumeHierarchy`` records into it and a test drives it alone.

The coarse cells next to the patch were stepped with the coarse flux through the faces
they share with it. The fine level computed the flux through the same faces on its finer
cells, in steps that add up to the coarse step. The register records both. It replaces
the coarse flux by the mean of the fine fluxes over the cells and over the steps, weighted
by the step lengths. What leaves one level then enters the other ([@Berger1989, Sec. 3]).
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field

import torch

from neurde.grid.patch import Patch
from neurde.grid.transfer import restrict

Tensor = torch.Tensor
type Encode = Callable[[str, Tensor], Tensor]
"""A function from a population label and its flux to coordinates."""
type Fluxes = Sequence[tuple[Tensor, Tensor]]
"""
The face fluxes of one axis, a ``(left, right)`` pair per population.

The pair is the flux through the faces of each cell, ``n + 1`` along the axis, as each of
the two cells that share the face reads it.
"""


@dataclass
class FluxRegister:
    """
    The fluxes of the last coarse step and of each patch step in it.

    The coarse fluxes are those that the coarse level applied.

    Args:
        patch: The patch whose faces the register covers.
        coarse: The coarse fluxes by axis. Empty at the start of a step.
        fine: For each axis, the fluxes and step lengths of the patch steps. Empty at the
            start of a step.
    """

    patch: Patch
    coarse: dict[int, Fluxes] = field(default_factory=dict)
    fine: dict[int, list[tuple[Fluxes, float]]] = field(default_factory=dict)

    def begin(self) -> None:
        """Forget the fluxes of the last step."""
        self.coarse.clear()
        self.fine.clear()

    def record_coarse(self, axis: int, fluxes: Fluxes) -> None:
        """
        Record the coarse flux that the coarse level applied along an axis.

        Args:
            axis: The spatial axis of the faces.
            fluxes: The face fluxes of the coarse level.
        """
        self.coarse[axis] = fluxes

    def record_fine(self, axis: int, fluxes: Fluxes, step: float) -> None:
        """
        Record the flux of one patch step along an axis.

        Args:
            axis: The spatial axis of the faces.
            fluxes: The face fluxes of the patch level.
            step: The length of the patch step.
        """
        self.fine.setdefault(axis, []).append((fluxes, step))

    def reflux(
        self,
        coordinates: Mapping[str, Tensor],
        labels: Sequence[str],
        *,
        dt: float,
        dx: float,
        encode_coarse: Encode,
        encode_fine: Encode,
    ) -> Tensor:
        """
        Correct, in place, the coarse cells next to the patch.

        Its own step used the coarse flux through each shared face. Each cell now takes the
        mean of the fine fluxes through the faces it shares with the patch. The mean runs
        over the faces and over the patch's steps, weighted by their lengths, which add up
        to the coarse step. Each flux goes to coordinates by *encode_coarse* or
        *encode_fine*. The cell below the patch
        along an axis has the shared face on its high side. The cell above it has the face
        on its low side.

        Args:
            coordinates: The coordinates of the coarse populations after the step
                (:mod:`~neurde.solver.finite_volume.amr.space`) by label, ``(B, M, *cells)``.
            labels: The population labels, in the order of the recorded fluxes.
            dt: The coarse step.
            dx: The coarse cell size.
            encode_coarse: Takes a coarse flux to coordinates.
            encode_fine: Takes a fine flux to coordinates.

        Returns:
            The cells corrected, a boolean mask ``(1, 1, *cells)``.
        """
        patch = self.patch
        dim = patch.dim
        some = coordinates[labels[0]]
        touched = torch.zeros(
            (1, 1, *some.shape[some.ndim - dim :]), dtype=torch.bool, device=some.device
        )
        for axis in range(dim):
            transverse = [a for a in range(dim) if a != axis]
            coarse_range = {a: slice(patch.lo[a], patch.hi[a]) for a in transverse}
            fine_range = {
                a: slice(patch.ghost, patch.ghost + patch.interior[a])
                for a in transverse
            }
            coarse_fluxes = self.coarse[axis]
            fine_steps = self.fine[axis]
            # Each entry is (coarse cell, coarse side, fine face, fine side, sign). The
            # coarse cell below reads its high face as `left`. The fine cell above that
            # face reads it as `right`. Above the patch, it is the other way.
            sides = (
                (patch.lo[axis] - 1, 0, patch.ghost, 1, 1.0),
                (patch.hi[axis], 1, patch.ghost + patch.interior[axis], 0, -1.0),
            )
            for index, label in enumerate(labels):
                population = coordinates[label]
                position = population.ndim - dim + axis
                for cell, coarse_side, fine_face, fine_side, sign in sides:
                    face = cell + 1 if coarse_side == 0 else cell
                    used = encode_coarse(
                        label,
                        _plane(
                            coarse_fluxes[index][coarse_side],
                            dim,
                            axis,
                            face,
                            coarse_range,
                        ),
                    )
                    seen = torch.stack(
                        [
                            step
                            * encode_fine(
                                label,
                                _plane(
                                    fine_fluxes[index][fine_side],
                                    dim,
                                    axis,
                                    fine_face,
                                    fine_range,
                                ),
                            )
                            for fine_fluxes, step in fine_steps
                        ]
                    ).sum(dim=0) / sum(step for _, step in fine_steps)

                    mean = restrict(
                        seen.squeeze(position), patch.ratio, dim - 1
                    ).unsqueeze(position)
                    target = [slice(None)] * population.ndim
                    target[position] = slice(cell, cell + 1)
                    for a, window in coarse_range.items():
                        target[population.ndim - dim + a] = window
                    population[tuple(target)] += sign * (dt / dx) * (used - mean)
                    touched[(0, 0, *target[2:])] = True
        return touched


def _plane(
    tensor: Tensor, dim: int, axis: int, index: int, ranges: Mapping[int, slice]
) -> Tensor:
    """Slice plane *index* along *axis* of *tensor*, over *ranges* of the other axes."""
    window = [slice(None)] * tensor.ndim
    window[tensor.ndim - dim + axis] = slice(index, index + 1)
    for other, span in ranges.items():
        window[tensor.ndim - dim + other] = span
    return tensor[tuple(window)]

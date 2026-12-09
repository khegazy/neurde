# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The isometries of a periodic box, and how each kind of field moves under one.

The augmentation code in `neurde.data` and the learned relaxation of the LBM solver
import it. It is a lattice-layer file because it acts on velocity sets and on no solver.

An isometry is a signed permutation of the axes (`axes`, `signs`) followed by a shift
along each axis. On cell indices, ``x'_k = signs[k] * x_{axes[k]} + shifts[k]`` modulo
the extent. Mirroring a cell-centred axis maps cell ``i`` to ``N - 1 - i``. The shift
composes with the mirror, so the centre that the mirror sits on does not matter.

The kind of a field (:class:`Law`) sets how it moves:

- A scalar is carried along: ``s'(x') = s(x)``.
- A vector rotates with the axes: ``u'_k = signs[k] * u_{axes[k]}``.
- An axial field, such as a vorticity or the curl of a polar vector, also picks up the
  determinant of the signed permutation. A mirror flips it.
- A population ``f_i`` moves with its link: ``f'_j(x') = f_i(x)``. The velocity ``c_j``
  is the image of ``c_i``. This is a permutation of the channels.
"""

from __future__ import annotations

import itertools
from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import Self

import torch

from neurde.lattice.velocity_set import EXACTNESS_TOLERANCE

Tensor = torch.Tensor


class Law(StrEnum):
    """The kind of a field, which sets how an isometry transforms it."""

    SCALAR = "scalar"
    VECTOR = "vector"
    AXIAL = "axial"
    """A pseudoscalar with one channel, or an axial vector with one channel per axis."""
    POPULATION = "population"


def permutation_parity(axes: Sequence[int]) -> int:
    """
    Return ``+1`` for an even permutation and ``-1`` for an odd one.

    Args:
        axes: A permutation of ``range(len(axes))``.

    Returns:
        The parity of the permutation.
    """
    inversions = sum(1 for i, a in enumerate(axes) for b in axes[i + 1 :] if a > b)
    return -1 if inversions % 2 else 1


@dataclass(frozen=True, slots=True)
class Isometry:
    """
    One element of the symmetry group of the box: a signed axis permutation and a shift.

    Args:
        axes: New axis ``k`` reads old axis ``axes[k]``.
        signs: ``-1`` where new axis ``k`` is mirrored, else ``1``.
        shifts: The number of cells that each new axis is rolled by.
    """

    axes: tuple[int, ...]
    signs: tuple[int, ...]
    shifts: tuple[int, ...]

    @property
    def determinant(self) -> int:
        """The determinant: ``+1`` for a rotation, ``-1`` for a reflection."""
        sign = permutation_parity(self.axes)
        for s in self.signs:
            sign *= s
        return sign

    @property
    def is_identity(self) -> bool:
        """Whether the isometry is the identity."""
        return (
            self.axes == tuple(range(len(self.axes)))
            and all(s == 1 for s in self.signs)
            and not any(self.shifts)
        )

    def space(self, x: Tensor) -> Tensor:
        """
        Move a field on its trailing spatial axes.

        Args:
            x: The field. Its last ``D`` axes are the spatial axes.

        Returns:
            The field after the permutation, the mirrors and the shifts.
        """
        rank = len(self.axes)
        lead = x.ndim - rank
        y = x.permute(*range(lead), *(lead + a for a in self.axes))
        flipped = [lead + k for k, s in enumerate(self.signs) if s < 0]
        if flipped:
            y = y.flip(flipped)
        rolled = [(shift, lead + k) for k, shift in enumerate(self.shifts) if shift]
        if rolled:
            y = y.roll(
                shifts=[shift for shift, _ in rolled], dims=[dim for _, dim in rolled]
            )
        return y

    def components(self, x: Tensor, *, channel_dim: int) -> Tensor:
        """
        Move the components of a vector field along its channel axis.

        The rule is ``u'_k = s_k u_{a_k}``, with signs ``s`` and axes ``a``.

        Args:
            x: The vector field, with one channel per axis on *channel_dim*.
            channel_dim: The axis of *x* that holds the components.

        Returns:
            The field with permuted and signed components, in the shape of *x*.
        """
        picked = x.index_select(
            channel_dim, torch.tensor(self.axes, dtype=torch.long, device=x.device)
        )
        shape = [1] * x.ndim
        shape[channel_dim] = len(self.signs)
        return picked * torch.tensor(self.signs, dtype=x.dtype, device=x.device).view(
            shape
        )

    def velocity_image(self, nodes: Tensor) -> Tensor:
        """
        Return the images of the velocities of a set under the isometry.

        The rule is ``(M c)_k = s_k c_{a_k}``, with signs ``s`` and axes ``a``.

        Args:
            nodes: The velocities, shape ``(Q, D)``.

        Returns:
            The images, shape ``(Q, D)``.
        """
        signs = torch.tensor(self.signs, dtype=nodes.dtype, device=nodes.device)
        return nodes[:, list(self.axes)] * signs

    @classmethod
    def point_group(cls, rank: int) -> tuple[Self, ...]:
        """
        Return every signed permutation of *rank* axes, without a shift.

        These are the ``2^rank * rank!`` isometries of the cube. The identity comes
        first.

        Args:
            rank: The number of axes.

        Returns:
            The isometries, with zero shifts.
        """
        return tuple(
            cls(axes, signs, (0,) * rank)
            for axes in itertools.permutations(range(rank))
            for signs in itertools.product((1, -1), repeat=rank)
        )

    def links(self, nodes: Tensor) -> Tensor:
        """
        Tell which velocity of a set is the image of which.

        Args:
            nodes: The velocities, shape ``(Q, D)``.

        Returns:
            A boolean tensor of shape ``(Q, Q)``. Entry ``[j, i]`` is true if ``c_j`` is
            the image of ``c_i``.
        """
        image = self.velocity_image(nodes)
        return (image[:, None, :] - nodes[None, :, :]).abs().amax(
            dim=-1
        ) < EXACTNESS_TOLERANCE

    def maps_onto(self, nodes: Tensor) -> bool:
        """
        Tell whether the isometry carries a velocity set onto itself.

        The map must take one node to one node. Only an isometry that fixes the shift of
        a shifted set carries it onto itself.

        Args:
            nodes: The velocities, shape ``(Q, D)``.

        Returns:
            True if the isometry carries the set onto itself.
        """
        return bool((self.links(nodes).sum(dim=1) == 1).all())

    def population_permutation(self, nodes: Tensor) -> Tensor:
        """
        Return the channel gather that moves the populations.

        The result is ``perm`` with ``f'_j = f[perm[j]]``. The velocity ``c_j`` is the
        image of ``c_{perm[j]}``. A velocity set that the isometry does not map onto
        itself, such as a shifted set or a set that is not symmetric, raises an error,
        since no population moves.

        Args:
            nodes: The velocities, shape ``(Q, D)``.

        Returns:
            The gather indices, shape ``(Q,)``, dtype ``long``.

        Raises:
            ValueError: If the isometry does not map the velocity set onto itself.
        """
        if not self.maps_onto(nodes):
            raise ValueError(
                "the velocity set is not mapped onto itself by this isometry "
                f"(axes={self.axes}, signs={self.signs}); a shifted or asymmetric "
                "set has no population permutation"
            )
        perm = torch.empty(nodes.shape[0], dtype=torch.long)
        sources, targets = self.links(nodes).nonzero(as_tuple=True)
        perm[targets] = sources
        return perm

    def move(
        self,
        x: Tensor,
        law: Law,
        *,
        channel_dim: int = 0,
        nodes: Tensor | None = None,
    ) -> Tensor:
        """
        Move a field by the isometry under a law.

        The field has its channels on *channel_dim* and its spatial axes last. A
        population needs the velocity *nodes* of its set.

        Args:
            x: The field.
            law: The kind of the field.
            channel_dim: The axis of *x* that holds the channels.
            nodes: The velocities of the set, shape ``(Q, D)``. Only a population needs
                them.

        Returns:
            The moved field.

        Raises:
            ValueError: If *law* is ``POPULATION`` and *nodes* is `None`.
        """
        match law:
            case Law.SCALAR:
                return self.space(x)
            case Law.AXIAL:
                moved = self.space(x)
                if x.shape[channel_dim] == 1:
                    return moved * self.determinant
                return (
                    self.components(moved, channel_dim=channel_dim) * self.determinant
                )
            case Law.VECTOR:
                return self.components(self.space(x), channel_dim=channel_dim)
            case Law.POPULATION:
                if nodes is None:
                    raise ValueError("a population needs the nodes of its velocity set")
                perm = self.population_permutation(nodes).to(x.device)
                return self.space(x.index_select(channel_dim, perm))

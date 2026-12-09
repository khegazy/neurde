# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The gauge: which frame the populations of a cell live in.

A population is a function of the particle velocities of its nodes. The *gauge* says
where those nodes sit. The fixed gauge keeps them on the lattice (``xi = c``, scaled to
the reference temperature of the lattice). A solver is parameterized by its gauge,
whether it transports by face fluxes (the finite-volume DUGKS) or by interpolation along
the nodes (a semi-Lagrangian LBM). The equilibrium that a population relaxes toward is a
polynomial in the velocity of the cell.

A gauge is a function of the observables and the lattice, with no solver state, so one
gauge serves every solver.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

import torch

from neurde.kinetic.contracts import NodeFrame

if TYPE_CHECKING:
    from neurde.lattice import Lattice

Tensor = torch.Tensor


class Gauge(ABC):
    """The frame of a cell, from its velocity and temperature, and its nodes."""

    @abstractmethod
    def frame(self, velocity: Tensor, temperature: Tensor) -> NodeFrame:
        """
        Return the frame of cells with the given observables.

        Args:
            velocity: The velocity of each cell, of shape ``(B, D, *spatial)``.
            temperature: The temperature of each cell, of shape ``(B, 1, *spatial)``.

        Returns:
            The bulk velocity and the temperature that the cells' nodes are defined in.
        """

    @abstractmethod
    def variance(self, temperature: Tensor) -> Tensor:
        """
        Return the variance of the nodes of cells with the given temperature.

        A viscosity is taken over this variance: ``tau = nu / c^2``.

        Args:
            temperature: The temperature of each cell, of shape
                ``(B, 1, *spatial)``.

        Returns:
            The variance, of the same shape as ``temperature``.
        """

    @abstractmethod
    def nodes(self, lattice: Lattice, velocity: Tensor, temperature: Tensor) -> Tensor:
        """
        Return the node velocities of a lattice in the frame of the cells.

        The velocities are lab-referred. A moment is summed against them.

        Args:
            lattice: The lattice that gives the nodes.
            velocity: The velocity of each cell, of shape ``(B, D, *spatial)``.
            temperature: The temperature of each cell, of shape
                ``(B, 1, *spatial)``.

        Returns:
            The node velocities, of shape ``(B, Q, D, *spatial)``.
        """


class FixedGauge(Gauge):
    """
    A gauge whose nodes are the lattice's own, in a frame at rest.

    The frame has the temperature that the lattice is a quadrature for,
    ``reference_temperature``.

    Args:
        reference_temperature: The temperature of the frame at rest.
    """

    def __init__(self, reference_temperature: float) -> None:
        self.reference_temperature = reference_temperature

    def frame(self, velocity: Tensor, temperature: Tensor) -> NodeFrame:
        """
        Return the frame at rest at the reference temperature.

        Args:
            velocity: The velocity of each cell, of shape ``(B, D, *spatial)``. Only its
                shape is read.
            temperature: The temperature of each cell, of shape ``(B, 1, *spatial)``.
                Only its shape is read.

        Returns:
            The frame with zero velocity and ``reference_temperature`` in every cell.
        """
        return NodeFrame(
            torch.zeros_like(velocity),
            torch.full_like(temperature, self.reference_temperature),
        )

    def variance(self, temperature: Tensor) -> Tensor:
        """
        Return the reference temperature as the variance of the nodes.

        Args:
            temperature: The temperature of each cell, of shape
                ``(B, 1, *spatial)``. Only its shape is read.

        Returns:
            ``reference_temperature`` in every cell, of the shape of ``temperature``.
        """
        return torch.full_like(temperature, self.reference_temperature)

    def nodes(self, lattice: Lattice, velocity: Tensor, temperature: Tensor) -> Tensor:
        """
        Return the nodes of the lattice at rest, the same in every cell.

        The nodes are those of the lattice, scaled to the ``reference_temperature`` of
        the gauge. They are the lattice's own when the two temperatures are equal.

        Args:
            lattice: The lattice that gives the nodes.
            velocity: The velocity of each cell, of shape ``(B, D, *spatial)``.
                Only its shape is read.
            temperature: The temperature of each cell, of shape
                ``(B, 1, *spatial)``. Only its shape is read.

        Returns:
            The node velocities, of shape ``(B, Q, D, *spatial)``.
        """
        return lattice.peculiar_velocities(
            torch.zeros_like(velocity),
            torch.full_like(temperature, self.reference_temperature),
        )

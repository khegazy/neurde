# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The ``Realizability`` contract: what a conservative flux limiter must know of a physics.

A physics states three things that the limiter does not know. They are the physical flux
of its conserved variables, a speed that no wave of the state exceeds, and the set that
the state must stay in. The speed sets the dissipation of the first-order flux.

The limiter of the finite-volume solver
(:class:`~neurde.solver.finite_volume.transport.realizability.RealizabilityLimiter`) reads this
contract. The compressible fluid and MHD physics implement it. It is a separate file, so
that the solver depends on the contract and not on a physics.

A finite-volume step is realizable where the state it produces is one that the physics
allows. Examples are a positive density and a non-negative internal energy. At a shock,
the high-order flux can produce a state outside that set. The invariant-domain family
removes this with a limiter on the *conserved variables* ([@Zhang2011]; [@Hu2013]; [@Guermond2016]). The limiter blends the high-order flux
with a first-order flux of the cell states, which cannot leave the set. It uses one
blending factor per face. The factor is the largest one that keeps both cells in the set.
"""

from __future__ import annotations

import abc
from collections.abc import Mapping
from typing import TYPE_CHECKING, ClassVar

if TYPE_CHECKING:
    from torch import Tensor

type State = Mapping[str, Tensor]
"""
The conserved quantities of a physics, by the name of the declared moment.

Each tensor has shape ``(B, C, *spatial)``, like the observable of that name. ``C`` is the
number of components of a vector.
"""


class Realizability(abc.ABC):
    """The flux, the wave speed and the admissible set of a physics' conserved state."""

    entropy_relaxation: ClassVar[float]
    """
    The share of the least entropy of its neighbourhood that a cell may end below.

    The minimum principle holds for the exact solution. It holds to second order for a
    physics in a smooth flow. In such a flow, the truncation error moves the entropy of
    an extremum by a few per cent of the variation of the flow.

    If the limiter demands the principle to the digit, it acts everywhere and costs a
    smooth flow its accuracy. A share above the truncation error keeps the limiter
    silent where the flow is resolved. The share must stay well below the collapse that
    the limiter guards against. At the foot of a shock, the entropy of the cell falls by
    an order of magnitude.
    """

    reflects: ClassVar[bool] = False
    """
    Whether :meth:`mirror` is defined.

    The limiter does not act around a wall for a physics that has no mirror image of its
    state.
    """

    def mirror(self, state: State, axis: int) -> dict[str, Tensor]:
        """
        Return the mirror image of a cell, as the cell past a wall has it.

        The wall is normal to ``axis``. The mirror image reverses the normal velocity of
        the cell and keeps its density and internal energy. The first-order flux against
        it lets no mass and no energy through the wall.

        Args:
            state: The conserved state of the cell next to the wall.
            axis: The spatial axis that is normal to the wall.

        Returns:
            The conserved state of the cell past the wall, with the keys of ``state``.

        Raises:
            NotImplementedError: If the physics has no mirror image of a state. Such a
                physics has ``reflects`` false.
        """
        raise NotImplementedError(
            f"{type(self).__name__} has no mirror image of a state"
        )

    @abc.abstractmethod
    def flux(self, state: State, axis: int) -> dict[str, Tensor]:
        """
        Return the physical flux of every conserved quantity along an axis.

        The flux of a quantity is what its populations carry in their first moment.

        Args:
            state: The conserved state of the cells.
            axis: The spatial axis of the flux.

        Returns:
            The fluxes by quantity name, each of shape ``(B, C, *spatial)``.
        """

    @abc.abstractmethod
    def speed(self, state: State, axis: int) -> Tensor:
        """
        Return a speed along an axis that no wave of the state exceeds.

        The speed is the transport speed plus the fastest wave. The first-order flux takes
        it as its dissipation.

        Args:
            state: The conserved state of the cells.
            axis: The spatial axis of the speed.

        Returns:
            The speed, of shape ``(B, 1, *spatial)``.
        """

    @abc.abstractmethod
    def admissible(self, state: State) -> Tensor:
        """
        Tell whether each cell of a state is realizable.

        Args:
            state: The conserved state of the cells.

        Returns:
            A boolean tensor of shape ``(B, 1, *spatial)``. It is true where the cell is
            realizable.
        """

    @abc.abstractmethod
    def entropy(self, state: State) -> Tensor:
        """
        Return a specific entropy of the cells of a state.

        Any increasing function of the physical specific entropy is valid. A cell may not
        end below the least entropy of itself and its neighbours. This is the minimum
        principle of the entropy ([@Khobalatte1994]).

        Args:
            state: The conserved state of the cells.

        Returns:
            The entropy, of shape ``(B, 1, *spatial)``.
        """

# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The map between the frames of the cell populations of a finite-volume run.

The finite-volume solver builds one :class:`FrameMap`. The transports and the face pass
import it. It holds no reference to the solver, so the face-flux and the semi-Lagrangian
transports share one object. The same code serves every spatial dimension. It lives in
its own file because the transports, the boundaries and the AMR transfers read it, and
none of them owns it.

The map follows [@Kallikounis2022, Sec. II C]. It shows the populations of a cell, in the
frame ``(u, T)`` they are in, as seen from another frame. A run in the fixed gauge keeps
its populations as they are, because every cell is in the frame of the lattice.
:class:`FixedFrameMap` is that map. It moves nothing and carries no moments.

The cell reframe applies the map to every cell at the end of a step. The observables of
the new frame are then known from the advected populations
[@Kallikounis2022, Sec. III B 4].
"""

from __future__ import annotations

import itertools
from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, override

import torch

from neurde.fields import Fields
from neurde.kinetic.contracts import (
    GradPopulationContract,
    NodeFrame,
)
from neurde.kinetic.polynomials.hermite.grad import (
    contract_exponents,
    populations_from_raw_moments,
    raw_moments,
)
from neurde.utils.compile import compiled_method
from neurde.utils.layout import pin_velocity_components

if TYPE_CHECKING:
    from neurde.context.numeric import Numeric
    from neurde.solver.finite_volume.populations.kinetics import ForceShift, Kinetics

Tensor = torch.Tensor
Moments = dict[tuple[int, ...], Tensor]


def node_entries(populations: Tensor, dim: int) -> Moments:
    """
    Split a population into the entries that a stencil gathers.

    The entries are one ``(B, *spatial)`` field for each index of the leading axes of the
    population, keyed by that index. The leading axes are the node and, for a vector
    population, the component. In the fixed gauge a cell holds its populations in the one
    frame of the lattice. So the stencil moves the populations themselves from cell to cell,
    and not their moments in a frame.

    Args:
        populations: The population, shape ``(B, *lead, *spatial)``.
        dim: The number of spatial axes.

    Returns:
        The entries, keyed by the index of the leading axes.
    """
    lead = populations.shape[1 : populations.ndim - dim]
    return {
        index: populations[(slice(None), *index)]
        for index in itertools.product(*(range(n) for n in lead))
    }


def entries_populations(entries: Moments, like: Tensor) -> Tensor:
    """
    Stack the entries of :func:`node_entries` back into a population.

    Args:
        entries: The entries, keyed by the index of the leading axes.
        like: A tensor with the layout of the population.

    Returns:
        The population with the layout of *like*, whose :func:`node_entries` are *entries*.
    """
    return torch.stack(list(entries.values()), dim=1).reshape(like.shape)


class FrameMap(ABC):
    """
    The map between the frames of the cell populations, and the cell reframe.

    The gauge of the run fixes what a frame is. :class:`FixedFrameMap` has one frame, the
    lattice's, so it moves nothing and carries no moments. The solver builds the map once.

    Args:
        numeric: The single :class:`~neurde.context.numeric.Numeric` of the run, with the
            floors. The map shares it by reference.
        kinetics: The :class:`~neurde.solver.finite_volume.populations.kinetics.Kinetics` of
            the run, with the lattices, the gauge, the equilibria and the observable
            recovery. The map shares it by reference.
        pinned_velocity_components: The lattice velocity channels with no spatial axis,
            ``range(grid.dim, D)``. Every velocity that the reframe writes has them zeroed.
    """

    def __init__(
        self,
        numeric: Numeric,
        kinetics: Kinetics,
        pinned_velocity_components: tuple[int, ...],
    ) -> None:
        self.numeric = numeric
        self.kinetics = kinetics
        self.pinned_velocity_components = tuple(pinned_velocity_components)

    # -- the Grad map --------------------------------------------------------------

    def raw_population_moments(
        self,
        pops: Tensor,
        src: NodeFrame,
        *,
        grad_contract: GradPopulationContract,
    ) -> Moments:
        """
        Return the raw moments of populations in their own frame.

        A ghost cell is built from them, because a boundary condition acts on moments. The
        ghost is rebuilt into populations from them. A fixed-gauge frame map has no use for
        them in its transform (:meth:`population_moments`).

        Args:
            pops: The populations.
            src: The frame that the populations are in.
            grad_contract: The Grad contract of the populations.

        Returns:
            The raw moments. A population with leading axes has the leading index in the key.
        """
        lead = pops.ndim - src.velocity.ndim
        if lead:
            out: Moments = {}
            for k in range(pops.shape[1]):
                for e, v in self.raw_population_moments(
                    pops[:, k], src, grad_contract=grad_contract
                ).items():
                    out[(k, *e)] = v
            return out
        return raw_moments(
            pops,
            self.kinetics.lattice_for(grad_contract),
            src,
            grad_contract=grad_contract,
        )

    @abstractmethod
    def stencil_entries(
        self,
        pops: Tensor,
        src: NodeFrame,
        *,
        dim: int,
        grad_contract: GradPopulationContract,
    ) -> Moments:
        """
        Return what a semi-Lagrangian stencil moves from cell to cell for populations.

        The entries are the raw moments of the populations in their own frame *src*. In the fixed
        gauge they are the populations themselves (:func:`node_entries`).

        Args:
            pops: The populations of *dim* spatial axes.
            src: The frame that the populations are in.
            dim: The number of spatial axes.
            grad_contract: The Grad contract of the populations.

        Returns:
            The entries, keyed by index.
        """

    @abstractmethod
    def populations_from_entries(
        self,
        entries: Moments,
        dst: NodeFrame,
        like: Tensor,
        *,
        grad_contract: GradPopulationContract,
    ) -> Tensor:
        """
        Build the populations in the frame *dst* from their :meth:`stencil_entries`.

        In the fixed gauge a cell holds its populations in the one frame of the lattice. The
        populations are then the entries.

        Args:
            entries: The entries of the cells.
            dst: The frame to build the populations in.
            like: A tensor with the layout, the dtype and the device of the result.
            grad_contract: The Grad contract of the populations.

        Returns:
            The populations of the cells in the frame *dst*.
        """

    def populations_from_moments(
        self,
        moments: Moments,
        dst: NodeFrame,
        like: Tensor,
        *,
        grad_contract: GradPopulationContract,
    ) -> Tensor:
        """
        Build the populations in the frame *dst* whose raw moments are *moments*.

        This is the rebuild half of :meth:`transform_populations`. A caller that holds the
        moments of many states, stacked along the batch axis, uses it to move them all into
        one frame.

        Args:
            moments: The raw moments.
            dst: The frame to build the populations in.
            like: A tensor with the layout, the dtype and the device of the result.
            grad_contract: The Grad contract of the populations.

        Returns:
            The populations in the frame *dst*.
        """
        if like.ndim > dst.velocity.ndim:
            return torch.stack(
                [
                    self.populations_from_moments(
                        {e[1:]: v for e, v in moments.items() if e[0] == k},
                        dst,
                        like[:, k],
                        grad_contract=grad_contract,
                    )
                    for k in range(like.shape[1])
                ],
                dim=1,
            )
        lattice = self.kinetics.lattice_for(grad_contract)
        exponents, order = contract_exponents(
            lattice.velocities.shape[-1], grad_contract
        )
        return populations_from_raw_moments(
            moments, lattice, dst, exponents=exponents, max_order=order, like=like
        )

    @abstractmethod
    def transform_populations(
        self,
        pops: Tensor,
        src: NodeFrame,
        dst: NodeFrame,
        *,
        grad_contract: GradPopulationContract,
    ) -> Tensor:
        """
        Show populations from the frame *dst* instead of the frame *src*.

        ``grad_contract`` selects the moment order that the transform preserves. In the
        fixed gauge both frames are the frame of the lattice, so the transform is the
        identity.

        Args:
            pops: The populations.
            src: The frame that the populations are in.
            dst: The frame to see them from.
            grad_contract: The Grad contract of the populations.

        Returns:
            The populations in the frame *dst*.
        """

    @abstractmethod
    def lift_flux(
        self,
        outgoing: Tensor,
        incoming: Tensor,
        nodes: tuple[Tensor, Tensor],
        frames: tuple[NodeFrame, NodeFrame],
        *,
        grad_contract: GradPopulationContract,
    ) -> tuple[Tensor, Tensor]:
        """
        Hand the half-range flux of a face to its two cells, as a population on each.

        The flux is one set of numbers for both cells. Each cell gets the populations on its
        own nodes whose raw moments, through the order of the contract, are those numbers
        (the rebuild half of :meth:`transform_populations`). In the fixed gauge both cells
        share the nodes of the lattice, and the half-range sum is already a population on
        them.

        Args:
            outgoing: ``v_n f`` on the nodes of the low cell where it moves toward the
                face, zero elsewhere, shape ``(B, Q, *spatial)``.
            incoming: ``v_n f`` on the nodes of the high cell where it moves toward the
                face, zero elsewhere.
            nodes: The node velocities of the low and the high cell, shape
                ``(B, Q, D, *spatial)``.
            frames: The frames of the low and the high cell.
            grad_contract: The Grad contract of the population.

        Returns:
            The flux as a population on the nodes of the low cell and on those of the high
            cell.
        """

    @abstractmethod
    def stencil_moments(
        self,
        nodes: Sequence[Fields],
        label: str,
        *,
        grad_contract: GradPopulationContract,
        floor: float,
    ) -> Moments:
        """
        Return the :meth:`population_moments` of population *label* in every state.

        The states are those of a stencil.

        Each state is in its own frame. The states are stacked along the batch axis in the
        order of *nodes*. The method acts on tensors, so it compiles.

        Args:
            nodes: The states of the stencil.
            label: Population label.
            grad_contract: The Grad contract of the population.
            floor: Lower bound of the temperature of a frame.

        Returns:
            The stacked moments. They are empty where the transform needs none.
        """

    @abstractmethod
    def stencil_populations(
        self,
        nodes: Sequence[Fields],
        moments: Mapping[str, Moments],
        frame: NodeFrame,
    ) -> Sequence[Mapping[str, Tensor]]:
        """
        Return the populations of every state of a stencil, seen from the frame *frame*.

        A round of the corrector of a face is one rebuild of the Grad expansion per population,
        from the *moments* taken once per pass (:meth:`stencil_moments`). It is not one per
        state, because the destination frame is the same for all of them.

        Args:
            nodes: The states of the stencil.
            moments: The stacked :meth:`stencil_moments` of each population, by label.
            frame: The frame of the face, with one value per face.

        Returns:
            The populations by label of each state, in the order of *nodes*.
        """

    # -- the cell reframe ----------------------------------------------------------

    def reframe(
        self,
        fields: Fields,
        *,
        old_velocity: Tensor,
        old_temperature: Tensor,
        shift: ForceShift | None,
    ) -> None:
        """
        Reframe the cells after the advect [@Kallikounis2022, Sec. II C].

        The advected populations in ``fields.dists`` are in the old frame. They become the
        tilde populations of ``t^{n+1}`` in the new frame of each cell. The policy is shared
        by all spatial dimensions.

        The order is: observables of the new frame with floors, Grad transform, then the
        conserved moments again from the transformed populations. The method acts on tensors,
        so it compiles.

        Args:
            fields: The carrier. The method updates it in place.
            old_velocity: The velocity of the frame that the advected populations are in.
            old_temperature: The temperature of that frame.
            shift: The shift of the staged source
                (:meth:`~neurde.solver.finite_volume.populations.kinetics.Kinetics.conserved_from_pops`),
                or ``None``.
        """
        compiled_method(self._reframe)(
            fields,
            old_velocity=old_velocity,
            old_temperature=old_temperature,
            shift=shift,
        )

    def _reframe(
        self,
        fields: Fields,
        *,
        old_velocity: Tensor,
        old_temperature: Tensor,
        shift: ForceShift | None,
    ) -> None:
        probe = self.kinetics.observable_probe(
            self.kinetics.populations.subset(fields.dists),
            velocity=old_velocity,
            temperature=old_temperature,
            shift=shift,
            porosity=fields.observables.get("porosity"),
        )
        mass = self.kinetics.populations.mass_observable
        observables = fields.observables
        observables[mass] = self.numeric.clamp_floor(probe.observables[mass])
        observables["velocity"] = self.pin_unused_velocity(
            probe.observables["velocity"]
        )
        observables["temperature"] = self.numeric.clamp_floor(
            probe.observables["temperature"]
        )
        self.transform_to_new_frame(
            fields, old_velocity=old_velocity, old_temperature=old_temperature
        )
        u = observables["velocity"]
        T = observables["temperature"]
        u_bad = ~torch.isfinite(u).all(dim=1, keepdim=True)
        T_bad = ~torch.isfinite(T)
        observables["velocity"] = torch.where(u_bad, torch.zeros_like(u), u)
        observables["temperature"] = torch.where(
            T_bad, torch.full_like(T, self.numeric.floor), T
        )
        self.kinetics.conserved_from_pops(fields, shift=shift)
        observables["velocity"] = self.pin_unused_velocity(observables["velocity"])

    def transform_to_new_frame(
        self,
        fields: Fields,
        *,
        old_velocity: Tensor,
        old_temperature: Tensor,
    ) -> None:
        """
        Transform ``fields.dists`` from the old frame into the new frame.

        The new frame is in ``fields.observables``.

        Args:
            fields: The carrier. The method updates its populations in place.
            old_velocity: The velocity of the old frame.
            old_temperature: The temperature of the old frame.
        """
        observables = fields.observables
        old_frame = self.kinetics.frame_of(old_velocity, old_temperature)
        new_frame = self.kinetics.frame_of(
            observables["velocity"], observables["temperature"]
        )
        for population in self.kinetics.populations.populations:
            fields.dists[population.label] = self.transform_populations(
                fields.dists[population.label],
                old_frame,
                new_frame,
                grad_contract=population.grad_contract,
            )

    def pin_unused_velocity(self, velocity: Tensor) -> Tensor:
        """
        Zero the lattice velocity channels that have no spatial axis.

        This is a geometry policy.

        Args:
            velocity: The velocity, shape ``(B, D, *spatial)``.

        Returns:
            The velocity with the pinned channels set to zero.
        """
        return pin_velocity_components(velocity, self.pinned_velocity_components)


class FixedFrameMap(FrameMap):
    """
    The frame map of the fixed gauge: every cell is in the frame of the lattice.

    A population needs no transform, so the map is the identity and carries no moments. A
    stencil moves the populations of the nodes themselves from cell to cell. The nodes of a
    face are those of the lattice, so a sample of the face does not depend on its frame.
    """

    @override
    def stencil_entries(
        self,
        pops: Tensor,
        src: NodeFrame,
        *,
        dim: int,
        grad_contract: GradPopulationContract,
    ) -> Moments:
        return node_entries(pops, dim)

    @override
    def populations_from_entries(
        self,
        entries: Moments,
        dst: NodeFrame,
        like: Tensor,
        *,
        grad_contract: GradPopulationContract,
    ) -> Tensor:
        return entries_populations(entries, like)

    @override
    def transform_populations(
        self,
        pops: Tensor,
        src: NodeFrame,
        dst: NodeFrame,
        *,
        grad_contract: GradPopulationContract,
    ) -> Tensor:
        return pops

    @override
    def lift_flux(
        self,
        outgoing: Tensor,
        incoming: Tensor,
        nodes: tuple[Tensor, Tensor],
        frames: tuple[NodeFrame, NodeFrame],
        *,
        grad_contract: GradPopulationContract,
    ) -> tuple[Tensor, Tensor]:
        flux = outgoing + incoming
        return flux, flux

    @override
    def stencil_moments(
        self,
        nodes: Sequence[Fields],
        label: str,
        *,
        grad_contract: GradPopulationContract,
        floor: float,
    ) -> Moments:
        return {}

    @override
    def stencil_populations(
        self,
        nodes: Sequence[Fields],
        moments: Mapping[str, Moments],
        frame: NodeFrame,
    ) -> Sequence[Mapping[str, Tensor]]:
        return [node.dists for node in nodes]


__all__ = ["FixedFrameMap", "FrameMap"]

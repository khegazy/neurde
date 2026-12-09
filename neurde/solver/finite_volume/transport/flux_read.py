# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The flux-form read of the semi-Lagrangian transport, in the class ``FluxRead``.

``FluxRead`` computes what crosses each face in a step. It integrates the reconstruction over the
interval that the nodes moving toward the face sweep.

A read at the departure points is not conservative where the nodes of a cell are not those of
its neighbours. In that read each destination takes the populations at the departure points of
its nodes. The weights with which one source cell is read, summed over the destinations that
read it, are then not one. So what leaves a cell is not what it holds, and the mass of a
periodic box drifts.

The flux form keeps the books by construction. Take the face between two cells, in the frame
that the gauge gives both. The nodes that move toward the face carry across it the integral of
the reconstruction over the interval they sweep in the step, ``v dt``. The cell the flux leaves
loses what the cell it enters gains. The frame map moves each amount into the own frame of the
cell. The frame map is that of the DUGKS face pass.

The reconstruction is the profile of the donor cell
(:class:`~neurde.solver.finite_volume.reconstruction.profile.Profile`). It comes from any
:class:`~neurde.solver.finite_volume.reconstruction.schemes.Reconstruction`. It is the parabola of the K3
kernel of the pull-based read, a limited slope, or the fifth-order TENO5 or MP5 profile. A node
has the Courant number ``s = |v| dt / dx``, at most one. Its flux is the integral of the profile
over the ``s`` of the donor cell that lies next to the face. For the K3 profile through the cell
``donor``, the cell ``far`` behind it and the cell ``opp`` ahead of it, the flux is::

    flux = s donor + phi (A (opp - donor) + B (donor - far)),
    A = s (1 - s) (2 - s) / 6,   B = s (1 - s) (1 + s) / 6.

The limiter function ``phi`` multiplies the two corrections. It is [@Reyhanian2023, Eq. 52]
(:func:`k3_phi`). Its argument is the ratio of the differences of the zeroth moment of the
population across the cells. A difference that is no larger than the roundoff of that moment
counts as zero. It has one value per node direction at each face. Without a
limiter it is 1. The paper does not contain this combination. The axes go one after the other
(Lie splitting), with the frames held at the start of the step.

The flux is a flux, so a periodic box keeps what it holds of every conserved quantity to roundoff
with no repair. The flux of each face goes through the realizability limiter
(:class:`~neurde.solver.finite_volume.transport.realizability.RealizabilityLimiter`) when the physics
has one.

Every axis has ``n + 1`` faces. A face can read cells past an end of the domain. Those are the
ghost cells of the condition of the face
(:class:`~neurde.solver.finite_volume.transport.ghosts.DomainEdges`). Past a wall they are the ghost cells
of the wall (:meth:`~neurde.solver.finite_volume.boundaries.walls.GhostWalls.ghost_moments`). Each ghost
cell is the raw moments of the cell. The Grad map moves them into the frame of the face, as it
moves the moments of the interior cells. The sweep removes the mass flux of a face between the
gas and a solid cell, because a wall is impermeable. It does not update a solid cell. On a
periodic axis the face behind the first cell is the face ahead of the last cell. The sweep
computes one flux for it, and not two that agree to roundoff.

``FluxRead`` is a separate file because ``SemiLagrangianTransport`` in
:mod:`neurde.solver.finite_volume.transport.semi_lagrangian` wraps it. The transport adapts it to the
contract of :mod:`neurde.solver.finite_volume.transport.base`. A merge would mix that contract with the
arithmetic of the sweep.

References:
- [@Lin1996]: the flux-form semi-Lagrangian scheme.
- [@Qiu2010].
- [@Kallikounis2022]: the frame map of the DUGKS face pass.
- [@Reyhanian2023]: the K3 kernel.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import torch

from neurde.solver.finite_volume.reconstruction.schemes import ThincReconstruction
from neurde.solver.finite_volume.transport.discontinuities import (
    along_populations,
    discontinuity_flags,
)
from neurde.solver.finite_volume.transport.dugks.face_stencil import (
    face_pair_divergence,
)
from neurde.utils.compile import compiled_method
from neurde.utils.tensor import broadcast_spatial_mask, dtype_eps

if TYPE_CHECKING:
    from neurde.context.context import NeurdeContext
    from neurde.fields import Fields
    from neurde.kinetic.contracts import (
        GradPopulationContract,
        NodeFrame,
    )
    from neurde.solver.finite_volume.populations.frames import FrameMap, Moments
    from neurde.solver.finite_volume.populations.kinetics import Kinetics
    from neurde.solver.finite_volume.reconstruction.schemes import Reconstruction
    from neurde.solver.finite_volume.transport.base import FluxTap
    from neurde.solver.finite_volume.transport.ghosts import DomainEdges
    from neurde.solver.finite_volume.transport.realizability import RealizabilityLimiter

Tensor = torch.Tensor


def k3_phi(ratio: Tensor) -> Tensor:
    """
    Return the K3-TVD limiter of a slope ratio.

    [@Reyhanian2023, Eq. 52] defines it. The
    limiter is ``8 r`` below ``1/8``, one up to ``3``, ``2 / (r - 1)`` beyond, and zero for
    ``r <= 0``. Read literally, the paper's ``2 / (r - 1)`` is negative on ``0 < r < 1``. It would
    zero the limiter where the field is smooth. The function takes it to bound the limiter only for
    ``r > 1``. It is 1 at ``r = 3``.

    Args:
        ratio: The ratio of two differences of the zeroth moment across cells.

    Returns:
        The limiter values, same shape as *ratio*.
    """
    beyond = torch.where(
        ratio > 1.0, 2.0 / (ratio - 1.0), torch.full_like(ratio, torch.inf)
    )
    return torch.clamp(
        torch.minimum(torch.clamp(8.0 * ratio, max=1.0), beyond), min=0.0
    )


def slope_ratio(numerator: Tensor, denominator: Tensor, noise: Tensor) -> Tensor:
    """
    Divide two differences and give one where the denominator is noise.

    The ratio then multiplies a difference that is noise as well. Without the test a
    uniform part of a field, where both differences are the roundoff of a sum, gives a ratio
    of 1e16 or of -1e16 that roundoff alone decides, and so a limiter value of 0 or 1. The
    consistent initialization of a gas on the K3 function did not converge for that
    reason: the number of faces where the function was below 1 grew from 3 to 67 over its
    iterations. Two mirror images of a tube then ended at different iterates.

    Args:
        numerator: The numerator.
        denominator: The denominator, same shape as *numerator*.
        noise: The size of a difference that is roundoff, broadcast against *denominator*.

    Returns:
        ``numerator / denominator``, with one where ``abs(denominator) <= noise``.
    """
    zero = denominator.abs() <= noise
    return torch.where(
        zero,
        torch.ones_like(numerator),
        numerator / torch.where(zero, 1.0, denominator),
    )


class FluxRead:
    """
    The conservative read of a finite-volume step on the semi-Lagrangian transport.

    The solver builds it once.

    Args:
        kinetics: The population model and its gauge.
        frames: The frame map that moves a population between frames.
        context: The run's context. Its grid is the mesh.
        limiter: The realizability limiter of the physics, or ``None`` for a physics with none.
        reconstruction: The profile of a cell. The read takes its ``radius`` cells either side
            of the donor.
        limited: Whether the K3 function ``phi`` limits the profile. It is made for the K3
            profile, the parabola through three cells, and for no other.
        cells_swept: The most cells that a node sweeps in a step, the CFL number rounded up.
            A node that sweeps more than one cell carries the cells it crosses whole and the
            part of the last one that it reaches.

    Raises:
        ValueError: If a node can sweep more than one cell and the read has a limiter that is
            made for one cell.
    """

    def __init__(
        self,
        kinetics: Kinetics,
        frames: FrameMap,
        context: NeurdeContext,
        *,
        limiter: RealizabilityLimiter | None,
        reconstruction: Reconstruction,
        limited: bool,
        cells_swept: int = 1,
    ) -> None:
        if cells_swept > 1:
            if limited:
                raise ValueError(
                    "the K3 limiter is derived for a sweep of at most one cell: "
                    f"the step sweeps up to {cells_swept}"
                )
            if isinstance(reconstruction, ThincReconstruction):
                raise ValueError(
                    "a tanh step is flagged for the donor beside a face only: "
                    f"the step sweeps up to {cells_swept} cells"
                )
        self.kinetics = kinetics
        self.frames = frames
        self.context = context
        self.limiter = limiter
        self.reconstruction = reconstruction
        self.limited = limited
        self.cells_swept = cells_swept

    @property
    def reach(self) -> int:
        """
        The count of cells past a face of the domain or a wall that a face reads.

        It is the radius of the reconstruction of the farthest donor, plus one for the other
        side of the face. The farthest donor lies ``cells_swept - 1`` cells from the face.
        """
        return self.reconstruction.radius + self.cells_swept

    def advect(
        self,
        fields: Fields,
        dt: float | Tensor,
        edges: DomainEdges,
        *,
        flux_tap: FluxTap | None = None,
    ) -> None:
        """
        Move the populations of *fields* in place, one axis after the other.

        Each cell holds its populations in the frame its observables give at the start of the step.

        Args:
            fields: The fields whose populations move.
            dt: The step, in the solver's units.
            edges: The cells past the faces of the domain and the walls.
            flux_tap: The callback that receives the fluxes each axis applies, or ``None``.
        """
        if self.limiter is not None:
            self.limiter.begin(fields, edges=edges)
        for axis, spacing in enumerate(self.context.grid.spacings):
            self.sweep(fields, axis, spacing, dt, edges, flux_tap)

    def stencil_moments(
        self, fields: Fields, axis: int, edges: DomainEdges
    ) -> dict[str, Moments]:
        """
        Return the moments of every cell of *axis* seen from its own frame.

        The moments include the cells a face reads on each side past the ends of the axis. Those
        are the cells of the other end, or the ghost cells of the conditions and the walls. The
        moments are the populations of the nodes.

        Args:
            fields: The fields whose populations the method reads.
            axis: The spatial axis of the sweep.
            edges: The cells past the faces of the domain and the walls.

        Returns:
            The moments by population label. Each is a mapping from an exponent to a tensor of
            shape ``(B, *spatial)``, extended by twice ``reach`` cells along *axis*.
        """
        kinetics = self.kinetics
        observables = fields.observables
        own = kinetics.frame_of(observables["velocity"], observables["temperature"])
        moments: dict[str, Moments] = {}
        for population in kinetics.populations.populations:
            pops = fields.dists[population.label]
            moments[population.label] = self.frames.stencil_entries(
                pops,
                own,
                dim=self.context.grid.D,
                grad_contract=population.grad_contract,
            )
        if edges.walls is not None:
            moments = dict(
                edges.walls.ghost_moments(
                    fields, moments, self.frames, radius=self.reach
                )
            )
        return dict(
            edges.extend(
                moments,
                radius=self.reach,
                axes=[axis],
                populations={label: fields.dists[label] for label in moments},
            )
        )

    def sweep(
        self,
        fields: Fields,
        axis: int,
        spacing: float,
        dt: float | Tensor,
        edges: DomainEdges,
        flux_tap: FluxTap | None,
    ) -> None:
        """
        Move the populations by what crosses the ``n + 1`` faces of *axis* in the step.

        The method writes the populations it leaves to ``fields.dists``. A solid cell keeps its
        populations.

        Args:
            fields: The fields whose populations move.
            axis: The spatial axis of the sweep.
            spacing: The cell width along *axis*, in the units of the grid.
            dt: The step, in the solver's units.
            edges: The cells past the faces of the domain and the walls.
            flux_tap: The callback that receives the fluxes of the axis, or ``None``.
        """
        dim = self.context.grid.D
        normal_dim = axis - dim
        kinetics = self.kinetics
        observables = fields.observables
        framed_observables = {
            name: observables[name] for name in kinetics.frame_observables
        }
        beyond = edges.neighbours(framed_observables, axis)
        spatial = 2 + axis
        cells = framed_observables[kinetics.populations.mass_observable].shape[spatial]

        def sides(name: str) -> tuple[Tensor, Tensor]:
            """
            Return the observable of the cell on the low and the high side of each face.

            The cell on a side is the neighbour of the cell ahead. Past the end it is the ghost
            of the condition. At a wall it is the ghost of the wall.

            Args:
                name: The name of the observable.

            Returns:
                The low-side and the high-side values, each ``n + 1`` cells long along *axis*.
            """
            value = framed_observables[name]
            return (
                torch.cat(
                    (beyond.lower[name], value.narrow(spatial, cells - 1, 1)),
                    dim=spatial,
                ),
                torch.cat(
                    (value.narrow(spatial, 0, 1), beyond.upper[name]), dim=spatial
                ),
            )

        (velocity_low, velocity_high), (temperature_low, temperature_high) = (
            sides("velocity"),
            sides("temperature"),
        )
        cell = [
            kinetics.frame_of(velocity_low, temperature_low),
            kinetics.frame_of(velocity_high, temperature_high),
        ]
        # The gauge gives every cell and face one frame, so the cell below a face holds it.
        face = cell[0]
        nodes = kinetics.population_velocities(face.velocity, face.temperature)
        extended = self.stencil_moments(fields, axis, edges)
        flags = self.donor_flags(fields, axis, edges)
        read = compiled_method(self.population_flux)
        fluxes = {
            population.label: read(
                population.grad_contract,
                fields.dists[population.label],
                extended[population.label],
                nodes[population.label],
                face,
                cell,
                flags,
                torch.as_tensor(
                    dt, dtype=face.velocity.dtype, device=face.velocity.device
                ),
                axis=axis,
                spacing=spacing,
                periodic=edges.periodic[axis],
            )
            for population in kinetics.populations.populations
        }
        if edges.walls is not None:
            stopped = edges.walls.wall_faces(
                axis, periodic=edges.periodic[axis]
            ).stop_mass_flux(
                {label: pair[0] for label, pair in fluxes.items()},
                {label: pair[1] for label, pair in fluxes.items()},
                left_temperature=temperature_low,
                right_temperature=temperature_high,
                kinetics=kinetics,
            )
            fluxes = {label: (stopped[0][label], stopped[1][label]) for label in fluxes}
        populations = {
            label: fields.dists[label] for label in kinetics.populations.labels
        }
        if self.limiter is not None:
            fluxes = dict(
                self.limiter.limit(
                    populations,
                    fluxes,
                    axis=axis,
                    normal_dim=normal_dim,
                    spacing=spacing,
                    dt=dt,
                )
            )
        if flux_tap is not None:
            flux_tap(axis, [fluxes[label] for label in kinetics.populations.labels])
        for label, (low_side, high_side) in fluxes.items():
            updated = populations[label] - dt * face_pair_divergence(
                low_side, high_side, normal_dim=normal_dim, spacing=spacing
            )
            # a solid cell is not a cell of the gas: what flows between it and the ghost
            # cells of a wall, or past the ones a face reads, is no state to keep
            fields.dists[label] = (
                updated
                if edges.walls is None
                else torch.where(
                    broadcast_spatial_mask(edges.walls.solid, updated),
                    populations[label],
                    updated,
                )
            )

    def population_flux(
        self,
        contract: GradPopulationContract,
        pops: Tensor,
        moments: Moments,
        nodes: Tensor,
        face: NodeFrame,
        cell: Sequence[NodeFrame],
        flags: tuple[Tensor, Tensor] | None,
        dt: Tensor,
        *,
        axis: int,
        spacing: float,
        periodic: bool,
    ) -> tuple[Tensor, Tensor]:
        """
        Compute the flux of one population through the ``n + 1`` faces of *axis*.

        The flux is what the cell behind a face loses and the cell ahead of it gains in the step.
        Each amount is in the own frame of its cell and is a flux per unit time. The function
        takes tensors and what the transport holds, so a compiled step fuses it.

        Args:
            contract: The Grad contract of the population.
            pops: The populations of the cells.
            moments: The moments of the cells, extended past the ends of the axis.
            nodes: The velocities of the nodes of the population at the faces. The component
                along *axis* is ``nodes[:, :, axis]``.
            face: The frame of the faces.
            cell: The frames of the cells below and above each face.
            flags: The discontinuity flags of the donor behind and the donor ahead of each
                face, from :meth:`donor_flags`. ``None`` means no flags.
            dt: The step as a tensor, in the solver's units.
            axis: The spatial axis of the sweep.
            spacing: The cell width along *axis*, in the units of the grid.
            periodic: Whether *axis* is periodic.

        Returns:
            Two fluxes. The first is what a face takes from the cell behind it. The second is
            what a face gives to the cell ahead of it. Each is in the frame of its cell.
        """
        dim = self.context.grid.D
        normal_dim = axis - dim
        radius, reach = self.reconstruction.radius, self.reach
        cells = pops.shape[normal_dim]
        node_axis = pops.ndim - dim - 1
        shape = list(pops.shape)
        shape[normal_dim] = cells + 1
        like = pops.new_empty(shape)
        far = self.cells_swept - 1
        seen = {
            k: self.frames.populations_from_entries(
                {
                    exponent: value.narrow(1 + axis, reach - 1 + k, cells + 1)
                    for exponent, value in moments.items()
                },
                face,
                like,
                grad_contract=contract,
            )
            for k in range(-radius - far, radius + 2 + far)
        }
        courant = nodes[:, :, axis] * (dt / spacing)
        courant = courant.reshape(
            courant.shape[0], *(1,) * (pops.ndim - courant.ndim), *courant.shape[1:]
        )
        along = courant.abs()
        flag_up, flag_down = (
            (None, None)
            if flags is None
            else (along_populations(f, pops) for f in flags)
        )
        # The nodes that sweep ``along`` cells toward the face carry the donor cell beside
        # it up to ``along``, and the cell ``j`` farther back up to ``along - j``: whole
        # for a node that crosses it, partly for the last one, and nothing beyond.
        up_flux = down_flux = None
        for j in range(self.cells_swept):
            reached = (along - j).clamp(0.0, 1.0)
            behind = [seen[k - j] for k in range(-radius, radius + 1)]
            ahead = [seen[k + j] for k in range(radius + 1, 1 - radius - 1, -1)]
            up = self.reconstruction.flagged_profile(behind, flag_up)
            down = self.reconstruction.flagged_profile(ahead, flag_down)
            if self.limited:
                zeroth = {k: seen[k].sum(dim=node_axis, keepdim=True) for k in seen}
                # a sum of the nodes of a population is good to this many ulps of its largest term
                noise = (
                    pops.shape[node_axis]
                    * dtype_eps(pops)
                    * torch.stack([zeroth[k].abs() for k in (-1, 0, 1, 2)]).amax(dim=0)
                )
                up = up.scaled(
                    k3_phi(
                        slope_ratio(
                            zeroth[0] - zeroth[-1], zeroth[1] - zeroth[0], noise
                        )
                    )
                )
                down = down.scaled(
                    k3_phi(
                        slope_ratio(zeroth[1] - zeroth[2], zeroth[0] - zeroth[1], noise)
                    )
                )
            up_part = up.integral(0.5 - reached, 0.5)
            down_part = down.integral(0.5 - reached, 0.5)
            up_flux = up_part if up_flux is None else up_flux + up_part
            down_flux = down_part if down_flux is None else down_flux + down_part
        assert up_flux is not None and down_flux is not None
        flux = torch.where(courant > 0, up_flux, -down_flux)
        # what the cell behind each face loses and the one ahead of it gains, each in its
        # own frame, as a flux per unit time
        low_side, high_side = (
            self.frames.transform_populations(flux, face, frame, grad_contract=contract)
            * (spacing / dt)
            for frame in cell
        )
        if periodic:
            # the face behind the first cell is the one ahead of the last: one flux, not two
            # computed to roundoff, or the books of the box are only as good as the limiter
            # function's decision on a noise-level difference
            low_side, high_side = (
                torch.cat(
                    (x.narrow(normal_dim, cells, 1), x.narrow(normal_dim, 1, cells)),
                    dim=normal_dim,
                )
                for x in (low_side, high_side)
            )
        return low_side, high_side

    def donor_flags(
        self, fields: Fields, axis: int, edges: DomainEdges
    ) -> tuple[Tensor, Tensor] | None:
        """
        Flag the cells that hold a discontinuity along *axis*.

        The method flags only when the reconstruction steps in them. The flags come from
        :func:`~neurde.solver.finite_volume.transport.discontinuities.discontinuity_flags`. They apply to
        the donor behind each of the ``n + 1`` faces and the donor ahead of it.

        Args:
            fields: The fields whose observables the criterion reads.
            axis: The spatial axis of the sweep.
            edges: The cells past the faces of the domain and the walls.

        Returns:
            The flags of the donor behind and the donor ahead of each face, each with ``n + 1``
            cells along *axis*. ``None`` if the reconstruction does not step.
        """
        if not isinstance(self.reconstruction, ThincReconstruction):
            return None
        held = discontinuity_flags(
            self.reconstruction,
            fields.observables,
            axis,
            mass_observable=self.kinetics.populations.mass_observable,
            periodic=edges.periodic[axis],
            solid=None if edges.walls is None else edges.walls.solid,
        )
        ax = 2 + axis
        n = held.shape[ax]
        first, last = held.narrow(ax, 0, 1), held.narrow(ax, n - 1, 1)
        behind, ahead = (last, first) if edges.periodic[axis] else (first, last)
        extended = torch.cat((behind, held, ahead), dim=ax)
        return extended.narrow(ax, 0, n + 1), extended.narrow(ax, 1, n + 1)

# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The finite-volume transport of the DUGKS: face fluxes, their divergence and the reframe.

The transport takes the face fluxes of the bar-plus populations. It forms their divergence
over each cell. Then it reframes the result and recovers the observables of the cell.

The method is [@Kallikounis2022, Sec. III B 4]. The advected populations are the collided
ones minus the flux divergence [@Kallikounis2022, Eqs. 42-43, 52]. The reframe closes the
step [@Kallikounis2022, Sec. II C].

The file is separate because the solver builds the class as its ``Transport`` member and the
package ``__init__`` exports it. It sequences the axes, the limiter and the reframe around the
face pass of ``face_pass/``, which computes the fluxes of one axis.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import TYPE_CHECKING

import torch

from neurde.solver.finite_volume.transport.dugks.bar_plus import bar_plus_from_tilde
from neurde.solver.finite_volume.transport.dugks.face_axis import face_normal_dims
from neurde.solver.finite_volume.transport.dugks.face_stencil import (
    face_pair_divergence,
)
from neurde.solver.finite_volume.transport.ghosts import DomainEdges
from neurde.utils.compile import compile_scope

if TYPE_CHECKING:
    from neurde.context.context import NeurdeContext
    from neurde.fields import Fields
    from neurde.solver.finite_volume.collision.collision import Collided
    from neurde.solver.finite_volume.populations.frames import FrameMap
    from neurde.solver.finite_volume.populations.kinetics import Kinetics
    from neurde.solver.finite_volume.transport.base import FluxTap, StepContext
    from neurde.solver.finite_volume.transport.dugks.face_pass import FacePass
    from neurde.solver.finite_volume.transport.face_map import FaceMap
    from neurde.solver.finite_volume.transport.realizability import RealizabilityLimiter

Tensor = torch.Tensor


class DugksTransport:
    """
    The DUGKS transport, with its face pass.

    The solver builds it once.

    Args:
        face_pass: The face pass, which computes the interface fluxes.
        context: Run context. Its grid is the mesh.
        frames: Frame map that the reframe uses.
        kinetics: Population model that the observables are probed with.
        limiter: Realizability limiter of the fluxes. ``None`` leaves the fluxes unlimited.

    Attributes:
        flux_tap: Callback that a flux register uses to record the fluxes at a coarse-fine
            interface. ``None`` records nothing.
    """

    def __init__(
        self,
        face_pass: FacePass,
        context: NeurdeContext,
        frames: FrameMap,
        kinetics: Kinetics,
        limiter: RealizabilityLimiter | None = None,
    ) -> None:
        self.face_pass = face_pass
        self.context = context
        self.frames = frames
        self.kinetics = kinetics
        self.limiter = limiter
        self.flux_tap: FluxTap | None = None

    @property
    def cell_maps(self) -> Mapping[str, FaceMap]:
        """No maps: the face pass takes one sample of each face and iterates none."""
        return {}

    @property
    def reach(self) -> int:
        """The cells that a face flux reads on each side: the radius plus one."""
        return self.face_pass.reconstruction.radius + 1

    def advect_face_fluxes(
        self,
        populations: Sequence[Tensor],
        *,
        axes: Sequence[int],
        spacings: Sequence[float],
        normal_dims: Sequence[int],
        compute_fluxes: Callable[[int], Sequence[tuple[Tensor, Tensor]]],
        dt: float | Tensor,
    ) -> tuple[Tensor, ...]:
        """
        Apply face-flux advection over the supplied face-normal axes.

        The sequential accumulation ``(((phi - div_0) - div_1) ...)`` is part of the
        numerical contract [@Kallikounis2022, Secs. III B 3-4, Eqs. 42-43]. The population count is
        caller data. The limiter limits the fluxes of each axis against the populations that
        the earlier axes left.

        Args:
            populations: Populations to advect, one tensor per population in the order of
                the population labels.
            axes: Physical axes of the face normals, in the order of the passes.
            spacings: Cell size along each axis in *axes*.
            normal_dims: Tensor axis of the face normal for each axis in *axes*.
            compute_fluxes: Function from a physical axis to the pair of fluxes
                ``(into the low-side cell, into the high-side cell)`` of each population.
            dt: Step length.

        Returns:
            The advected populations, in the order of *populations*.
        """
        labels = self.kinetics.populations.labels
        updated = tuple(populations)
        for axis, spacing, normal_dim in zip(axes, spacings, normal_dims, strict=True):
            fluxes = compute_fluxes(axis)
            if self.limiter is not None:
                limited = self.limiter.limit(
                    dict(zip(labels, updated, strict=True)),
                    dict(zip(labels, fluxes, strict=True)),
                    axis=axis,
                    normal_dim=normal_dim,
                    spacing=spacing,
                    dt=dt,
                )
                fluxes = tuple(limited[label] for label in labels)
            if self.flux_tap is not None:
                self.flux_tap(axis, fluxes)
            updated = tuple(
                population
                - dt
                * face_pair_divergence(
                    flux_left, flux_right, normal_dim=normal_dim, spacing=spacing
                )
                for population, (flux_left, flux_right) in zip(
                    updated, fluxes, strict=True
                )
            )
        return updated

    def prepare(
        self,
        fields: Fields,
        equilibria: Mapping[str, Tensor],
        collided: Collided,
        dt: float | Tensor,
    ) -> Mapping[str, Tensor]:
        """
        Build the bar-plus populations that the face fluxes use.

        The populations are [@Kallikounis2022, Eq. 46].

        Args:
            fields: The fields of the step.
            equilibria: The equilibrium populations by label.
            collided: The result of the collide.
            dt: The step, in the solver's units.

        Returns:
            The bar-plus populations by label.
        """
        return bar_plus_from_tilde(
            fields,
            equilibria,
            heat=collided.heat,
            taus=collided.taus,
            mass_label=self.kinetics.populations.mass_label,
            dt=dt,
            sources=collided.sources,
            force_centering=self.face_pass.force_centering,
        )

    def advect(
        self,
        fields: Fields,
        collided: Mapping[str, Tensor],
        prepared: Mapping[str, Tensor],
        step: StepContext,
    ) -> Mapping[str, Tensor]:
        """
        Advect the collided populations, one axis after another.

        The method is [@Kallikounis2022, Sec. III B 4]. Each axis takes the flux divergence [@Kallikounis2022, Eq. 52] of the fluxes that the face pass builds
        from the *prepared* bar-plus populations. The result is the collided populations minus
        the divergence, still in the old frame.

        Args:
            fields: The fields of the step.
            collided: The collided populations by label.
            prepared: The bar-plus populations that :meth:`prepare` built.
            step: The inputs of the step.

        Returns:
            The advected populations by label.
        """
        labels = self.kinetics.populations.labels
        grid = self.context.grid
        if self.limiter is not None:
            self.limiter.begin(
                fields,
                edges=DomainEdges.build(
                    kinetics=self.kinetics,
                    frames=self.frames,
                    grid=grid,
                    boundary=step.boundary,
                    radius=1,
                    time=fields.observables["time"],
                    dt=step.dt,
                    walls=self.face_pass.walls,
                ),
            )

        flags = self.face_pass.donor_flags(fields, step.boundary)

        def compute_fluxes(spatial_axis: int) -> tuple[tuple[Tensor, Tensor], ...]:
            result = self.face_pass.fluxes(
                spatial_axis,
                prepared,
                fields,
                boundary=step.boundary,
                force=step.force,
                flags=flags,
            )
            if step.observer is not None:
                step.observer.after_face_pass(fields, spatial_axis, result)
            return tuple((result.flux0[label], result.flux1[label]) for label in labels)

        updated = self.advect_face_fluxes(
            tuple(collided[label] for label in labels),
            axes=tuple(range(grid.D)),
            spacings=grid.spacings,
            normal_dims=face_normal_dims(grid.D),
            compute_fluxes=compute_fluxes,
            dt=step.dt,
        )
        return dict(zip(labels, updated, strict=True))

    def finalize(
        self,
        fields: Fields,
        advected: Mapping[str, Tensor],
        old_velocity: Tensor,
        old_temperature: Tensor,
        step: StepContext,
    ) -> None:
        """
        Reframe the advected populations and recover the observables of the cells.

        The reframe follows [@Kallikounis2022, Sec. II C and Eqs. 6-8]. It leaves the tilde
        populations of ``t^{n+1}`` in ``fields.dists``.

        Args:
            fields: The fields that receive the populations and the observables.
            advected: The advected populations by label.
            old_velocity: The velocity of the frame each cell held when the step started.
            old_temperature: The temperature of the frame each cell held when the step
                started.
            step: The inputs of the step.
        """
        for label, population in advected.items():
            fields.dists[label] = population
        # The rest of the post-advect observables are eager. The reframe takes the compiled
        # kernels that the face pass does.
        with compile_scope(step.compile_active):
            self.frames.reframe(
                fields,
                old_velocity=old_velocity,
                old_temperature=old_temperature,
                shift=step.force_shift,
            )

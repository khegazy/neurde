# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The DUGKS face pass as a member of the solver, the interface fluxes of one spatial axis.

:class:`FacePass` follows [@Kallikounis2022, Sec. III B 3-4]. The solver builds it once
and reads it as
``solver.transport.face_pass``. It runs the pass phase by phase. Each phase is a module of
functions of explicit parameters: ``stencil``, ``predictor``, ``muscl``, ``corrector``,
``finalize`` and ``forcing``. The populations of a pass carry the symbols
of [@Kallikounis2022]: ``tilde``, ``bar_plus``, ``bar`` and ``raw``.

The file is separate because it is the solver member that composes the functions of
``face_pass/``. Only the package ``__init__`` exports it.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
from typing import TYPE_CHECKING

import torch

from neurde.config.common.boundary_conditions import PeriodicFace
from neurde.fields import Fields
from neurde.kinetic.contracts import GradPopulationContract
from neurde.solver.finite_volume.reconstruction.schemes import ThincReconstruction
from neurde.solver.finite_volume.transport.discontinuities import discontinuity_flags
from neurde.solver.finite_volume.transport.dugks.face_axis import FaceAxis
from neurde.solver.finite_volume.transport.dugks.face_pass import (
    corrector,
    finalize,
    forcing,
    muscl,
    predictor,
    stencil,
)
from neurde.solver.finite_volume.transport.dugks.face_pass.context import (
    FaceFluxConfig,
    FacePassContext,
)
from neurde.solver.finite_volume.transport.dugks.face_pass.corrector import (
    FacePassPcResult,
)
from neurde.solver.finite_volume.transport.dugks.face_stencil import (
    FacePassStencil,
    NormalStencilSlots,
    to_face_canonical,
)
from neurde.utils.compile import compiled_method
from neurde.utils.differences import face_sides

if TYPE_CHECKING:
    from neurde.config.components.forcing import ForceCentering
    from neurde.config.finite_volume_policy_models import DugksTransportConfig
    from neurde.context.context import NeurdeContext
    from neurde.context.numeric import Numeric
    from neurde.solver.finite_volume.boundaries.state import BoundaryState
    from neurde.solver.finite_volume.boundaries.walls import GhostWalls
    from neurde.solver.finite_volume.collision.collision import FiniteVolumeCollision
    from neurde.solver.finite_volume.forcing.staged import StagedForce
    from neurde.solver.finite_volume.populations.frames import FrameMap, Moments
    from neurde.solver.finite_volume.populations.kinetics import Kinetics
    from neurde.solver.finite_volume.reconstruction.schemes import Reconstruction
    from neurde.solver.finite_volume.step.work import FiniteVolumeStepWork
    from neurde.solver.finite_volume.transport.dugks.face_pass.finalize import (
        FacePassFluxResult,
    )
    from neurde.utils.limiters import SlopeLimiter

Tensor = torch.Tensor


class FacePass:
    """
    The face pass of a DUGKS run: the fluxes through the faces of one spatial axis.

    The solver builds it once and the pass holds what it reads by reference. These are the
    run's ``numeric``, the ``kinetics``, the ``frames``, the ``collision`` and the mesh. They
    are also the MUSCL ``reconstruction``, the resolved face-PC ``config`` and the step
    ``work``. The pass holds no solver.

    The caller gives the rest per call (:meth:`fluxes`). That is the domain ``boundary``,
    which the initial condition stages after the solver is built, and the staged ``force`` of
    the step. ``force_centering`` is fixed once the forcing is attached, and held.

    Four methods are compiled as functions of tensors
    (:func:`~neurde.utils.compile.compiled_method`). Each is a bound method of this one
    instance. They are the start of the face, the moments of the stencil, the sample with
    its corrector and the flux finalize. They call the phase functions, which Dynamo inlines.

    Args:
        numeric: Device, precision and guards of the run.
        kinetics: Velocity sets, gauge and equilibria of the populations.
        frames: Grad transforms between frames.
        collision: The collision. Its relaxation time is the one that the raw recovery
            inverts.
        context: Run context. Its ``grid`` gives the mesh.
        reconstruction: MUSCL reconstruction. Its ``radius`` sets the stencil width.
        limiter: Slope limiter of the reconstruction.
        config: The DUGKS transport policy. ``face_pc`` sets the seed of the face
            predictor. ``reconstruction.muscl`` switches MUSCL on.
        work: Step work, on which the pass parks its scratch.
        force_centering: Force centering of the run.
    """

    def __init__(
        self,
        numeric: Numeric,
        kinetics: Kinetics,
        frames: FrameMap,
        collision: FiniteVolumeCollision,
        context: NeurdeContext,
        reconstruction: Reconstruction,
        limiter: SlopeLimiter,
        config: DugksTransportConfig,
        *,
        work: FiniteVolumeStepWork,
        force_centering: ForceCentering,
    ) -> None:
        self.numeric = numeric
        self.kinetics = kinetics
        self.frames = frames
        self.collision = collision
        self.run_context = context
        self.reconstruction = reconstruction
        self.limiter = limiter
        self.config = config
        self.work = work
        self.force_centering = force_centering
        self.walls: GhostWalls | None = None
        """The solid obstacles' ghost cells, when the run has link-wall obstacles."""

    # --------------------------------------------------------------------- the pass

    def context(
        self,
        face_axis: FaceAxis,
        stencil: FacePassStencil,
        *,
        step_dt: float | Tensor,
        force_sf: NormalStencilSlots | None = None,
        force_sg: NormalStencilSlots | None = None,
        force_tau: Mapping[str, NormalStencilSlots] | None = None,
        added: Tensor | None = None,
        force: StagedForce | None = None,
        porosity: tuple[Tensor, Tensor] | None = None,
    ) -> FacePassContext:
        """
        Build the inputs of one face pass over *stencil*, with the run's face-PC policy.

        Args:
            face_axis: Geometry of the face normal.
            stencil: Stencil of the pass.
            step_dt: Step length.
            force_sf: Normal-stencil slots of the staged ``sf`` source. ``None`` outside
                the characteristic force centering.
            force_sg: Normal-stencil slots of the staged ``sg`` source. ``None`` outside
                the characteristic force centering.
            force_tau: Normal-stencil slots of the relaxation time of each driven
                population, by label. ``None`` outside the characteristic force centering.
            added: Viscous time that the closures add, averaged to the faces.
                ``None`` when the run states no closure.
            force: Staged sources averaged to the faces. ``None`` when none was staged.
            porosity: Porosity of the cell below and of the cell above each face.
                ``None`` in a clear fluid.

        Returns:
            The face-pass context.
        """
        return FacePassContext(
            face=face_axis,
            config=FaceFluxConfig(
                floor=self.numeric.floor,
                mass_observable=self.kinetics.populations.mass_observable,
            ),
            stencil=stencil,
            step_dt=step_dt,
            use_muscl=self.config.reconstruction.muscl,
            force_sf=force_sf,
            force_sg=force_sg,
            force_tau=force_tau,
            added=added,
            force=force,
            porosity=porosity,
        )

    def donor_flags(
        self, fields: Fields, boundary: BoundaryState
    ) -> dict[int, Tensor] | None:
        """
        Flag the cells that hold a discontinuity along each spatial axis.

        The flags exist when the reconstruction steps in them
        (:func:`~neurde.solver.finite_volume.transport.discontinuities.discontinuity_flags`).

        Args:
            fields: Cell fields. The observables feed the flags.
            boundary: Domain boundary. Its periodic faces make the flags wrap.

        Returns:
            The flags by spatial axis. ``None`` when the reconstruction does not step.
        """
        reconstruction = self.reconstruction
        if not isinstance(reconstruction, ThincReconstruction):
            return None
        return {
            axis: discontinuity_flags(
                reconstruction,
                fields.observables,
                axis,
                mass_observable=self.kinetics.populations.mass_observable,
                periodic=isinstance(boundary.face(axis, "low"), PeriodicFace),
                solid=None if self.walls is None else self.walls.solid,
            )
            for axis in range(self.run_context.grid.D)
        }

    def fluxes(
        self,
        spatial_axis: int,
        bar_plus: Mapping[str, Tensor],
        fields: Fields,
        *,
        boundary: BoundaryState,
        force: StagedForce | None,
        flags: Mapping[int, Tensor] | None,
    ) -> FacePassFluxResult:
        """
        Compute the face pass of one spatial axis, in 1D, 2D or 3D.

        The result holds the fluxes of each population into the cells on the low and the
        high side, by label, in the storage layout.

        In a porous medium the cells of the stencil hold the populations per unit of fluid
        volume. The mass of the carrier is ``eps rho``. The flux through a face is the flux
        of the intrinsic fluid through the pores of the face
        (:func:`~neurde.porous.face_flux.through_the_pores`).
        A fluid at a uniform pressure stays uniform to the reconstruction, whatever it does
        to the porosity.

        Args:
            spatial_axis: Physical axis of the face normal.
            bar_plus: Bar-plus populations by label.
            fields: Cell fields.
            boundary: Domain boundary of the run.
            force: Sources that the step staged on the cells. ``None`` when it staged none.
            flags: Cells that hold a discontinuity, by axis
                (:meth:`donor_flags`). The step takes them once for all its passes.

        Returns:
            The fluxes of the pass, in the storage layout.
        """
        face_axis = FaceAxis.from_grid(
            self.run_context.grid,
            normal_axis=spatial_axis,
            velocity_dim=self.kinetics.lattice_for(GradPopulationContract.F).D,
        )
        strip = stencil.build_face_stencil(
            face_axis,
            bar_plus,
            fields,
            numeric=self.numeric,
            kinetics=self.kinetics,
            grid=self.run_context.grid,
            boundary=boundary,
            dt=self.work.require_dt(),
            radius=self.reconstruction.radius,
            walls=self.walls,
            flags=flags,
        )
        force_sf, force_sg, force_tau = forcing.characteristic_force_slots(
            face_axis,
            fields,
            boundary,
            self.kinetics,
            self.collision,
            dt=self.work.require_dt(),
            centering=self.force_centering,
            scratch=self.work.scratch,
        )
        face_force = forcing.face_staged_force(
            face_axis, force, boundary, self.kinetics
        )
        added = forcing.face_added_time(face_axis, fields, boundary, self.kinetics)
        face_porosity = None
        if "porosity" in fields.observables:
            porosity = to_face_canonical(
                fields.observables["porosity"], face_axis.storage_normal_dim
            )
            face_porosity = face_sides(
                porosity,
                porosity.ndim - 1,
                wrap=isinstance(boundary.face(spatial_axis, "low"), PeriodicFace),
            )
        result = self.between_states(
            self.context(
                face_axis,
                strip,
                step_dt=self.work.require_dt(),
                force_sf=force_sf,
                force_sg=force_sg,
                force_tau=force_tau,
                added=added,
                force=face_force,
                porosity=face_porosity,
            )
        )
        return result.in_storage_layout(face_axis.storage_normal_dim)

    def between_states(self, ctx: FacePassContext) -> FacePassFluxResult:
        """
        Run the face sample and the post-corrector flux finalization over *ctx*.

        The result covers one face-normal strip. [@Kallikounis2022, Sec. III B 3] gives the
        predictor and the corrector. The flux assembly of [@Kallikounis2022, Eq. 52] follows
        them.

        Args:
            ctx: Inputs of the pass.

        Returns:
            The fluxes of the strip, with the corrector result in ``pc``.
        """
        pc = self.run_face_pc(ctx)
        return replace(compiled_method(self.finalize_face_pass_fluxes)(ctx, pc), pc=pc)

    def run_face_pc(self, ctx: FacePassContext) -> FacePassPcResult:
        """
        Run the predictor and the corrector of *ctx* [@Kallikounis2022, Sec. III B 3].

        The predictor starts the face
        (:func:`~neurde.solver.finite_volume.transport.dugks.face_pass.predictor.initial_face`).
        The corrector samples the bar populations and takes their observables as the state of
        the face (:meth:`_sample_face`).

        Args:
            ctx: Inputs of the pass.

        Returns:
            The state of the face and the bar populations sampled in it, with the mask of the
            faces whose sample is non-physical.
        """
        face = compiled_method(self._initial_face)(ctx.stencil, ctx.face.spacing)
        moments = {
            population.label: compiled_method(self._stencil_population_moments)(
                ctx.stencil,
                population.label,
                population.grad_contract,
                ctx.config.floor,
            )
            for population in self.kinetics.populations.populations
        }
        bad = compiled_method(self._sample_face)(ctx, ctx.stencil, face, moments)
        return FacePassPcResult(
            bar_state=face, step_dt=ctx.step_dt, unbridged=bad if bad.any() else None
        )

    # ------------------------------------------------------------ compiled regions

    def finalize_face_pass_fluxes(
        self, ctx: FacePassContext, pc: FacePassPcResult
    ) -> FacePassFluxResult:
        """
        Finalize the fluxes after the corrector.

        The method calls
        :func:`~neurde.solver.finite_volume.transport.dugks.face_pass.finalize.face_fluxes`.

        Args:
            ctx: Inputs of the pass.
            pc: State of the face after the corrector.

        Returns:
            The fluxes of the pass.
        """
        return finalize.face_fluxes(
            ctx,
            pc,
            numeric=self.numeric,
            kinetics=self.kinetics,
            frames=self.frames,
            collision=self.collision,
        )

    def _initial_face(self, st: FacePassStencil, spacing: float) -> Fields:
        """The face before its sample, as a function of tensors."""
        return predictor.initial_face(
            st,
            spacing,
            config=self.config,
            numeric=self.numeric,
            kinetics=self.kinetics,
            frames=self.frames,
            limit=self.limiter.limit,
        )

    def _stencil_population_moments(
        self,
        st: FacePassStencil,
        label: str,
        contract: GradPopulationContract,
        floor: float,
    ) -> Moments:
        """
        Compute the moments of population *label* of the stencil.

        The computation uses tensors only.

        Args:
            st: Stencil of the face.
            label: Population label.
            contract: Grad contract of the population.
            floor: Lower bound of the temperature of a frame.

        Returns:
            The stacked moments of the frame map. They are empty in the fixed gauge.
        """
        return self.frames.stencil_moments(
            st.nodes(), label, grad_contract=contract, floor=floor
        )

    def _sample_face(
        self,
        ctx: FacePassContext,
        st: FacePassStencil,
        face: Fields,
        moments: Mapping[str, Moments],
    ) -> Tensor:
        """
        Sample the bar populations of *face* and take their observables as its state.

        Returns:
            The mask of the faces whose sampled state is non-physical.
        """
        muscl.sample_bar(
            ctx,
            st,
            face,
            moments,
            kinetics=self.kinetics,
            frames=self.frames,
            reconstruction=self.reconstruction,
            limit=self.limiter.limit,
        )
        return corrector.recover_face_corrector_observables(ctx, face, self.kinetics)

# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The ``SemiLagrangianTransport`` of a finite-volume step: it integrates each face.

Each face carries the integral over the interval that the nodes moving toward it sweep in the
step. [@Hosseini2024]
reads the populations of ``t^{n+1}`` at a cell at the
departure points of its nodes. Here the same characteristics are integrated over the faces of
the cell. That keeps the books by construction (:mod:`neurde.solver.finite_volume.transport.flux_read`).
No read has weights that fail to sum to one over the cells that give, and nothing needs repair
after it.

A stencil that reads past a face of the domain or a wall reads the ghost cells of
:mod:`neurde.solver.finite_volume.transport.ghosts` and
:meth:`~neurde.solver.finite_volume.boundaries.walls.GhostWalls.ghost_moments`.

:meth:`SemiLagrangianTransport.finalize` reframes the advected populations and recovers the
observables of the cells, as the face-flux transport does.

The class is a separate file because it implements the contract of
:mod:`neurde.solver.finite_volume.transport.base`. The package ``__init__`` and the finite-volume solver import
it. The DUGKS transport sits in its own package, and a merge would tie the two schemes together.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING

import torch

from neurde.solver.finite_volume.reconstruction import build_reconstruction
from neurde.solver.finite_volume.transport.flux_read import FluxRead
from neurde.solver.finite_volume.transport.ghosts import DomainEdges

if TYPE_CHECKING:
    from neurde.config.finite_volume_policy_models import SemiLagrangianTransportConfig
    from neurde.context.context import NeurdeContext
    from neurde.fields import Fields
    from neurde.solver.finite_volume.boundaries.walls import GhostWalls
    from neurde.solver.finite_volume.collision.collision import Collided
    from neurde.solver.finite_volume.populations.frames import FrameMap
    from neurde.solver.finite_volume.populations.kinetics import Kinetics
    from neurde.solver.finite_volume.transport.base import FluxTap, StepContext
    from neurde.solver.finite_volume.transport.face_map import FaceMap
    from neurde.solver.finite_volume.transport.realizability import RealizabilityLimiter

Tensor = torch.Tensor


class SemiLagrangianTransport:
    """
    The semi-Lagrangian transport.

    The solver builds it once. The flux of each face passes through the realizability limiter
    of the physics, if the physics has one.

    Args:
        config: The knobs of the transport: the reconstruction and the flux limiter.
        context: The run's context. The spacings of its grid turn a step into cells.
        frames: The frame map the flux goes through.
        kinetics: The population model the flux goes through.
        limiter: The realizability limiter of the physics, or ``None`` for a physics
            with no limiter.
        cells_swept: The most cells that a node sweeps in a step, the CFL number rounded up.
    """

    def __init__(
        self,
        config: SemiLagrangianTransportConfig,
        *,
        context: NeurdeContext,
        frames: FrameMap,
        kinetics: Kinetics,
        limiter: RealizabilityLimiter | None = None,
        cells_swept: int = 1,
    ) -> None:
        self.config = config
        self.context = context
        self.frames = frames
        self.kinetics = kinetics
        self.flux_read = FluxRead(
            kinetics,
            frames,
            context,
            limiter=limiter,
            reconstruction=build_reconstruction(config.reconstruction),
            limited=config.limiter == "k3_tvd",
            cells_swept=cells_swept,
        )
        # The solid obstacles of the run, set by the solver that has them.
        self.walls: GhostWalls | None = None
        self.flux_tap: FluxTap | None = None

    @property
    def cell_maps(self) -> Mapping[str, FaceMap]:
        """No maps: the flux read takes one sample of each face and iterates none."""
        return {}

    @property
    def reach(self) -> int:
        """
        The count of cells either side of a face that its flux reads.

        It is the ``reach`` of the flux reader.
        """
        return self.flux_read.reach

    def prepare(
        self,
        fields: Fields,
        equilibria: Mapping[str, Tensor],
        collided: Collided,
        dt: float | Tensor,
    ) -> Mapping[str, Tensor]:
        """
        Build nothing, as the flux goes from the collided populations alone.

        Args:
            fields: The fields of the step. The method does not read them.
            equilibria: The equilibrium populations by label. The method does not read them.
            collided: The result of the collide. The method does not read it.
            dt: The step, in the solver's units. The method does not read it.

        Returns:
            An empty mapping.
        """
        return {}

    def advect(
        self,
        fields: Fields,
        collided: Mapping[str, Tensor],
        prepared: Mapping[str, Tensor],
        step: StepContext,
    ) -> Mapping[str, Tensor]:
        """
        Move the collided populations in place, one axis after the other.

        The method puts the collided populations on *fields* first.

        Args:
            fields: The fields of the step.
            collided: The collided populations by label.
            prepared: Empty. The method does not read it.
            step: The inputs of the step.

        Returns:
            The populations of ``t^{n+1}`` by label.
        """
        fields.dists.update(collided)
        edges = DomainEdges.build(
            kinetics=self.kinetics,
            frames=self.frames,
            grid=self.context.grid,
            boundary=step.boundary,
            radius=self.flux_read.reach,
            time=fields.observables["time"],
            dt=step.dt,
            walls=self.walls,
        )
        self.flux_read.advect(fields, step.trial_dt, edges, flux_tap=self.flux_tap)
        return {label: fields.dists[label] for label in collided}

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

        The solver hands back what it added to the populations after the flux. That is the
        sources of the physics, evaluated from the observables at the start of the step.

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
        self.frames.reframe(
            fields,
            old_velocity=old_velocity,
            old_temperature=old_temperature,
            shift=step.force_shift,
        )

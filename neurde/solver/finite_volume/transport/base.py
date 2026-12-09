# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The ``Transport`` protocol of a finite-volume step and the ``StepContext`` it reads.

A finite-volume step is a collision, a transport and a closing of the observables. The collision is the
trapezoid BGK on the cell populations
(:class:`~neurde.solver.finite_volume.collision.collision.FiniteVolumeCollision`). The observables are the moments of
the closed populations. The transport turns the populations of
``t^n`` into the populations of ``t^{n+1}`` in between. It has two forms:

* The finite-volume DUGKS integrates the face fluxes of the bar-plus populations over each
  cell (:class:`~neurde.solver.finite_volume.transport.dugks.transport.DugksTransport`).
* A semi-Lagrangian scheme integrates the reconstruction over the interval that the nodes
  of each face sweep
  (:class:`~neurde.solver.finite_volume.transport.semi_lagrangian.SemiLagrangianTransport`).

The solver builds a transport once and keeps it as a member. The solver hands it the inputs of
each step as a :class:`StepContext`. The transport takes the mesh, the frame map and the kinetics
it needs when the solver builds it.

The contract is a separate file because the DUGKS transport, the semi-Lagrangian transport, the
flux reader and the package ``__init__`` all import it. Neither implementation can own it.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol

import torch

if TYPE_CHECKING:
    from neurde.fields import Fields
    from neurde.solver.finite_volume.boundaries.state import BoundaryState
    from neurde.solver.finite_volume.collision.collision import Collided
    from neurde.solver.finite_volume.diagnostics.observer import StepObserver
    from neurde.solver.finite_volume.forcing.staged import StagedForce
    from neurde.solver.finite_volume.populations.kinetics import ForceShift
    from neurde.solver.finite_volume.transport.face_map import FaceMap

Tensor = torch.Tensor

type FluxTap = Callable[[int, Sequence[tuple[Tensor, Tensor]]], None]
"""
A callback that receives the fluxes an axis applies, after the limiter.

It takes the axis and a ``(low side, high side)`` pair per population, in the order of the
population model. The low-side flux leaves the cell below a face. The high-side flux enters
the cell above the face.
"""


@dataclass(frozen=True)
class StepContext:
    """
    What a transport reads of the step in flight, besides the populations.

    Args:
        dt: The step, in the solver's units.
        trial_dt: The step the time-stepping policy takes. It is the ``dt`` of the carrier
            once the step is accepted.
        force: The sources staged for the step, or ``None``.
        force_shift: The velocity and energy the staged sources carry at a cell.
        boundary: The resolved ghost spec of each domain face. The step reads it and never
            writes it.
        observer: The observer the solver tells about the step, or ``None``.
        compile_active: Whether the solver runs the step with the compiled kernels.
    """

    dt: float | Tensor
    trial_dt: float
    force: StagedForce | None
    force_shift: ForceShift | None
    boundary: BoundaryState
    observer: StepObserver | None
    compile_active: bool


class Transport(Protocol):
    """
    The part of a finite-volume step that moves populations between cells.

    Attributes:
        flux_tap: The callback a flux register uses to record the fluxes at a
            coarse-fine interface. ``None`` records nothing.
    """

    flux_tap: FluxTap | None

    @property
    def cell_maps(self) -> Mapping[str, FaceMap]:
        """
        The cell maps that the transport leaves in a step, by name.

        The solver publishes each map once the step has reframed. A transport that works
        in no face has none.
        """
        ...

    @property
    def reach(self) -> int:
        """
        The count of cells either side of a face that its flux reads.

        A padded patch needs that many ghost cells. Then its interior is the interior of
        a larger grid.
        """
        ...

    def prepare(
        self,
        fields: Fields,
        equilibria: Mapping[str, Tensor],
        collided: Collided,
        dt: float | Tensor,
    ) -> Mapping[str, Tensor]:
        """
        Build what the transport needs of the collide besides the collided populations.

        The DUGKS face-flux scheme builds its bar-plus half step here. A physics that needs
        nothing returns an empty mapping. The function takes tensors only, so the solver
        compiles it with the collide.

        Args:
            fields: The fields of the step.
            equilibria: The equilibrium populations by label.
            collided: The result of the collide.
            dt: The step, in the solver's units.

        Returns:
            The built tensors by label, for :meth:`advect` to read.
        """
        ...

    def advect(
        self,
        fields: Fields,
        collided: Mapping[str, Tensor],
        prepared: Mapping[str, Tensor],
        step: StepContext,
    ) -> Mapping[str, Tensor]:
        """
        Move the collided populations between cells.

        The populations arrive in the frame the cell held when the step started.
        :meth:`finalize` puts them in the frame the cell ends in.

        Args:
            fields: The fields of the step.
            collided: The collided populations by label.
            prepared: What :meth:`prepare` built from the collide.
            step: The inputs of the step.

        Returns:
            The populations that arrive in each cell, by label.
        """
        ...

    def finalize(
        self,
        fields: Fields,
        advected: Mapping[str, Tensor],
        old_velocity: Tensor,
        old_temperature: Tensor,
        step: StepContext,
    ) -> None:
        """
        Write the populations of ``t^{n+1}`` and the observables of their frame.

        Args:
            fields: The fields that receive the populations and the observables.
            advected: The advected populations by label. They are in the frame
                ``(old_velocity, old_temperature)``.
            old_velocity: The velocity of the frame each cell held when the step started.
            old_temperature: The temperature of the frame each cell held when the step
                started.
            step: The inputs of the step.
        """
        ...

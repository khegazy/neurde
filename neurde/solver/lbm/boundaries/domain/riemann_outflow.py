# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Riemann-invariant outflow face that carries the physics' waves out of the domain.

At an outflow face with outward normal speed ``u_n``, an isentropic fluid has two waves.
The wave ``u_n + Phi(m)`` leaves at speed ``u_n + c(m)``. The wave ``u_n - Phi(m)``
enters at speed ``u_n - c(m)``. Here ``m`` is the mass, ``c`` is the wave speed and
``dPhi = c dm / m``. For shallow water, ``Phi = 2 sqrt(g h)``. These are the Riemann
invariants [@Stoker1957, Sec. 10.8].

The face advances the outgoing invariant with the implicit upwind step of
:class:`~neurde.solver.lbm.boundaries.domain.convective_outflow.ConvectiveOutflow`, at
its own local speed. It holds the incoming invariant at its value in the exterior state.
This gives a subcritical outflow the one condition it needs. It sends no wave back for a
wave that arrives along the normal. The normal velocity and the mass follow from the
pair. The face advects a velocity along the face out at ``max(u_n, 0)``. The face
rebuilds its populations from the equilibria of these observables and leaves streaming alone.

The physics supplies the invariant, its inverse and the wave speed:
:meth:`~neurde.physics_schemes.common.capabilities.RiemannInvariants.get_riemann_invariant`,
:meth:`~neurde.physics_schemes.common.capabilities.RiemannInvariants.get_mass_from_riemann_invariant`
and :meth:`~neurde.physics_schemes.common.capabilities.RiemannInvariants.get_wave_speed`. A
physics that does not provide them cannot carry waves out through this face.

The YAML ``type: riemann_outflow`` selects this class. Each face type has its own file
under ``domain/``, and the package ``__init__`` imports it.

References:
    - [@Stoker1957, Sec. 10.8]: The invariants.
    - [@Hirsch2007, Vol. 2, Sec. 19.2]: The characteristic boundary conditions.
    - [@Orlanski1976]: The upwind step.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, ClassVar

import torch

from neurde.fields import Fields
from neurde.io.rollout.geometry_metadata import BoundaryDisplayStyle
from neurde.physics_schemes.common.capabilities import RiemannInvariants
from neurde.solver.lbm.boundaries.base import BaseBoundary
from neurde.solver.lbm.boundaries.boundary_ops import (
    discretization_scales,
    interior_index,
    reference_mass,
    replace_faces_from_equilibria,
    replace_movedim_face,
    solve_planes,
)
from neurde.solver.lbm.boundaries.domain.convective_outflow import (
    ConvectiveOutflow,
)
from neurde.solver.lbm.boundaries.domain_face import owned_domain_faces
from neurde.solver.lbm.boundaries.registry import register_lbm_boundary
from neurde.solver.lbm.forcing.population_source import held_back_populations

if TYPE_CHECKING:
    from neurde.context.numeric import Numeric
    from neurde.solver.lbm.solver import LBMSolver
    from neurde.solver.lbm.stream.fixed.standard import StandardStream

Tensor = torch.Tensor


@register_lbm_boundary("riemann_outflow")
class RiemannOutflow(BaseBoundary):
    """
    Outflow on selected domain faces that carries the physics' waves out.

    Args:
        N_spatial_dims: Number of spatial axes.
        dimensions: Axis index of each face. A negative index counts from the last axis.
        boundaries: Side of each face, parallel to ``dimensions``. 0 is low and 1 is
            high.
        numeric: The run's precision and device.
        velocity: Velocity of the exterior along the outward normal, in case units. A
            positive value leaves the domain. Use 0 for a quiet exterior and the
            through-flow speed for a channel. It has no default, because a wrong value
            pushes the face toward a flow that the domain does not have.
        mass: Mass of the exterior (the density, or the depth for shallow water), in
            case units. ``None`` takes the mass of the initial condition, else the
            reference mass of the physics, else 1 (as for
            :class:`~neurde.solver.lbm.boundaries.domain.pressure_outlet.PressureOutlet`).

    Raises:
        ValueError: If an entry of ``boundaries`` is not 0 or 1.
    """

    DISPLAY: ClassVar[BoundaryDisplayStyle] = BoundaryDisplayStyle(
        key="riemann_outflow",
        label="Riemann outflow",
        color="#B279A2",
    )
    open_state: ClassVar[bool] = True
    uniform_medium: ClassVar[bool] = True

    def __init__(
        self,
        N_spatial_dims: int,
        dimensions: Sequence[int],
        boundaries: Sequence[int],
        numeric: Numeric,
        velocity: float,
        mass: float | None = None,
    ) -> None:
        super().__init__(N_spatial_dims, dimensions, boundaries, numeric)
        for bnd in boundaries:
            if bnd not in (0, 1):
                raise ValueError(f"boundaries entries must be 0 or 1; got {bnd!r}")
        self.velocity = velocity
        self.mass = mass
        # Per-face state the last step set (not checkpointed, as for ConvectiveOutflow).
        self._hist: dict[str, tuple[Tensor, Tensor]] = {}
        self._waves: RiemannInvariants | None = None
        self._dt: float | None = None
        self._dx_t: tuple[float, ...] | None = None

    def refresh_from_solver(self, solver: LBMSolver) -> None:
        """
        Read the Riemann invariants of the physics and the grid scales of the solver.

        Args:
            solver: The live solver.

        Raises:
            NotImplementedError: If the physics of ``solver`` has no Riemann invariants.
        """
        if not isinstance(solver.physics, RiemannInvariants):
            raise NotImplementedError(
                f"{type(solver.physics).__name__} has no Riemann invariants: it states no "
                "isentropic wave speed for a boundary to carry out"
            )
        self._waves = solver.physics
        dt, dx_t = discretization_scales(solver)
        self._dt = dt
        self._dx_t = tuple(dx_t)

    def spatial_update(
        self, spatial_grid: Sequence[int], streaming: StandardStream
    ) -> StandardStream:
        """
        Record the grid and leave the stream as it is.

        Args:
            spatial_grid: Number of cells along each spatial axis.
            streaming: The stream of the solver. The condition does not edit it.

        Returns:
            ``streaming``, unchanged.
        """
        super().spatial_update(spatial_grid, streaming)
        return streaming

    def __call__(self, solver: LBMSolver, fields: Fields) -> Fields:
        """Advance the invariants on each owned face and rebuild its populations."""
        observables = fields.observables
        dists = fields.dists
        active = owned_domain_faces(self, solver)
        if not active:
            return fields

        ctx = "RiemannOutflow"
        waves = self._waves
        if waves is None or self._dt is None or self._dx_t is None:
            raise RuntimeError(
                f"{ctx}: lattice dt/dx missing: refresh_from_solver has not run"
            )
        physics = solver.physics
        key = physics.populations.mass_observable
        exterior_normal_velocity = solver.scalar_to("velocity", self.velocity)
        exterior_incoming = exterior_normal_velocity - waves.get_riemann_invariant(
            reference_mass(solver, self.mass)
        )

        for face in active:
            dx = (
                self._dx_t[face.face.axis]
                if face.face.axis < len(self._dx_t)
                else self._dx_t[0]
            )
            moved_mass = torch.movedim(observables[key], face.dim_idx, 0)
            moved_velocity = torch.movedim(observables["velocity"], face.dim_idx, 0)
            inner = interior_index(face.face.boundary_index, moved_mass.shape[0])
            inner_mass, inner_velocity = moved_mass[inner], moved_velocity[inner]
            last_mass, last_velocity = self._hist.get(
                face.cache_key, (inner_mass, inner_velocity)
            )

            # The face's outgoing invariant, advanced at the speed it travels at.
            last_normal = face.n_out * last_velocity[:, face.face.axis]
            speed = last_normal + waves.get_wave_speed(last_mass[:, 0])
            courant = torch.clamp(speed, min=0.0) * (self._dt / dx)
            outgoing = ConvectiveOutflow.orlanski_update(
                last_normal + waves.get_riemann_invariant(last_mass[:, 0]),
                face.n_out * inner_velocity[:, face.face.axis]
                + waves.get_riemann_invariant(inner_mass[:, 0]),
                courant,
            )
            normal = 0.5 * (outgoing + exterior_incoming)
            mass = waves.get_mass_from_riemann_invariant(
                0.5 * (outgoing - exterior_incoming)
            ).unsqueeze(1)

            # What lies along the face is carried out by the normal flow alone.
            courant_t = torch.clamp(last_normal, min=0.0) * (self._dt / dx)
            velocity = ConvectiveOutflow.orlanski_update(
                last_velocity, inner_velocity, courant_t.unsqueeze(1)
            ).clone()
            velocity[:, face.face.axis] = face.n_out * normal

            observables[key] = replace_movedim_face(
                observables[key], face.dim_idx, face.face.boundary_index, mass
            )
            observables["velocity"] = replace_movedim_face(
                observables["velocity"],
                face.dim_idx,
                face.face.boundary_index,
                velocity,
            )
            self._hist[face.cache_key] = (mass, velocity)

        mass_label = physics.populations.mass_label
        feqs = solve_planes(
            solver,
            mass_label,
            observables,
            active,
            spatial_shape=tuple(dists[mass_label].shape[2:]),
            windowed=False,
            like=fields,
            region="convective",
            context=ctx,
        )
        dists[mass_label] = replace_faces_from_equilibria(
            dists[mass_label],
            feqs,
            active,
            held_back=held_back_populations(solver, fields, mass_label),
        )
        return fields

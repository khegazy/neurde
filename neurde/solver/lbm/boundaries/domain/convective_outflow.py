# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Convective (Orlanski) outflow face for the LBM domain.

The face updates its macroscopic fields with a first-order convective condition. It then
rebuilds the face populations through the equilibrium providers of the solver. This is
the same observables-to-learned-closure path as
:class:`~neurde.solver.lbm.boundaries.domain.inlet.Inlet`. Unlike :class:`Neuman`, the
face does not rewrite the index tables of the stream.

The YAML ``type: convective_outflow`` selects this class. Each face type has its own
file under ``domain/``. ``RiemannOutflow`` imports the class for its ``orlanski_update``
step.

References:
    - [@Orlanski1976]: the first-order convective step.
    - [@Junk2008]: the outflow condition for the lattice Boltzmann method.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, ClassVar

import torch

from neurde.fields import Fields
from neurde.io.rollout.geometry_metadata import BoundaryDisplayStyle
from neurde.solver.lbm.boundaries.base import BaseBoundary
from neurde.solver.lbm.boundaries.boundary_ops import (
    discretization_scales,
    face_index,
    interior_index,
    replace_faces_from_equilibria,
    replace_movedim_face,
    solve_planes,
)
from neurde.solver.lbm.boundaries.domain_face import (
    DomainFaceRef,
    owned_domain_faces,
)
from neurde.solver.lbm.boundaries.registry import register_lbm_boundary
from neurde.solver.lbm.forcing.population_source import held_back_populations
from neurde.utils.tensor import dtype_eps

if TYPE_CHECKING:
    from neurde.context.numeric import Numeric
    from neurde.solver.lbm.solver import LBMSolver
    from neurde.solver.lbm.stream.fixed.standard import StandardStream

_SPEED_MODES = frozenset({"local", "mean", "fixed"})

Tensor = torch.Tensor


@register_lbm_boundary("convective_outflow")
class ConvectiveOutflow(BaseBoundary):
    """
    Orlanski convective outflow on selected domain faces.

    The face observables are the mass observable of the physics, ``velocity`` and, where it
    is a field, ``temperature``. The face advances them with ``∂_t φ + U_c ∂_n φ = 0``.
    It then resets the face populations from the equilibrium. Streaming stays unchanged.

    Args:
        N_spatial_dims: Number of spatial axes.
        dimensions: Axis index of each face. A negative index counts from the last axis.
        boundaries: Side of each face, parallel to ``dimensions``. 0 is low and 1 is
            high.
        numeric: The run's precision and device.
        speed: Rule for the convective speed ``U_c``. ``local`` uses the per-cell
            ``max(u_n, 0)`` with ``u_n`` along the outward normal. ``mean`` uses the
            face mean of that local speed. ``fixed`` uses ``speed_value``. Default
            ``local``.
        speed_value: Convective speed for ``speed='fixed'``, in lattice units. Default
            0.

    Raises:
        ValueError: If an entry of ``boundaries`` is not 0 or 1, or if ``speed`` is not
            ``local``, ``mean`` or ``fixed``.
    """

    holds_in_a_medium: ClassVar[bool] = True

    DISPLAY: ClassVar[BoundaryDisplayStyle] = BoundaryDisplayStyle(
        key="convective_outflow",
        label="convective outflow",
        color="#54A24B",
    )
    open_state: ClassVar[bool] = True

    def __init__(
        self,
        N_spatial_dims: int,
        dimensions: Sequence[int],
        boundaries: Sequence[int],
        numeric: Numeric,
        speed: str = "local",
        speed_value: float = 0.0,
    ) -> None:
        super().__init__(N_spatial_dims, dimensions, boundaries, numeric)
        for bnd in boundaries:
            if bnd not in (0, 1):
                raise ValueError(f"boundaries entries must be 0 or 1; got {bnd!r}")
        speed = speed.lower()
        if speed not in _SPEED_MODES:
            raise ValueError(
                f"unsupported ConvectiveOutflow speed {speed!r}; "
                f"use one of {sorted(_SPEED_MODES)}"
            )
        self.speed = speed
        self.speed_value = speed_value
        # Per-face Orlanski history (not checkpointed; resume later if needed).
        self._hist: dict[str, dict[str, Tensor]] = {}
        self._dt: float | None = None
        self._dx_t: tuple[float, ...] | None = None

    def refresh_from_solver(self, solver: LBMSolver) -> None:
        """
        Read the time step and the cell size of the solver's grid.

        Args:
            solver: The live solver.
        """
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

    @staticmethod
    def orlanski_update(
        phi_prev: Tensor,
        phi_interior: Tensor,
        lam: Tensor | float,
    ) -> Tensor:
        """
        Return the first-order Orlanski step ``(φ_prev + λ φ_int) / (1 + λ)``.

        The step follows [@Orlanski1976].

        Args:
            phi_prev: The face value at the previous step.
            phi_interior: The value at the first interior node.
            lam: The Courant number ``λ = U_c Δt / Δx``. A scalar, or a tensor that
                broadcasts to the face shape.

        Returns:
            The new face value, in the dtype and on the device of ``phi_prev``.
        """
        if not isinstance(lam, torch.Tensor):
            lam = torch.as_tensor(lam, device=phi_prev.device, dtype=phi_prev.dtype)
        else:
            lam = lam.to(device=phi_prev.device, dtype=phi_prev.dtype)
        return (phi_prev + lam * phi_interior) / (1.0 + lam)

    def _convective_lambda(
        self,
        velocity_face: Tensor,
        *,
        face: DomainFaceRef,
        dt: float,
        dx: float,
    ) -> Tensor:
        u_n = face.n_out * velocity_face[:, face.face.axis]
        u_c = torch.clamp(u_n, min=0.0)
        if self.speed == "fixed":
            u_c = torch.full_like(u_c, max(self.speed_value, 0.0))
        elif self.speed == "mean":
            u_c = torch.full_like(u_c, float(u_c.mean().item()))
        return (u_c * (dt / max(dx, dtype_eps(u_c)))).unsqueeze(1)

    def _update_face_observable(
        self,
        field: Tensor,
        *,
        face: DomainFaceRef,
        lam: Tensor,
        prev_face: Tensor | None,
    ) -> tuple[Tensor, Tensor]:
        moved = torch.movedim(field, face.dim_idx, 0)
        face_idx = face_index(face.face.boundary_index, moved.shape[0])
        int_idx = interior_index(face.face.boundary_index, moved.shape[0])
        plane = moved[face_idx]
        interior = moved[int_idx]
        if prev_face is None:
            new_face = interior
        else:
            lam_b = lam
            while lam_b.ndim < plane.ndim:
                lam_b = lam_b.unsqueeze(-1)
            if lam_b.shape[1] == 1 and plane.shape[1] != 1:
                lam_b = lam_b.expand(plane.shape[0], plane.shape[1], *lam_b.shape[2:])
            new_face = self.orlanski_update(prev_face, interior, lam_b)
        return replace_movedim_face(
            field, face.dim_idx, face.face.boundary_index, new_face
        ), new_face

    def __call__(self, solver: LBMSolver, fields: Fields) -> Fields:
        """Advance the observables on each owned face and rebuild its populations."""
        observables = fields.observables
        dists = fields.dists
        active = owned_domain_faces(self, solver)
        if not active:
            return fields

        ctx = "ConvectiveOutflow"
        if self._dt is None or self._dx_t is None:
            raise RuntimeError(
                f"{ctx}: lattice dt/dx missing: refresh_from_solver has not run"
            )
        dt = self._dt
        dx_t = self._dx_t
        populations = solver.physics.populations
        mass = populations.mass_observable
        mass_label = populations.mass_label

        for face in active:
            dx = dx_t[face.face.axis] if face.face.axis < len(dx_t) else dx_t[0]
            prev = self._hist.get(face.cache_key, {})
            moved_v = torch.movedim(observables["velocity"], face.dim_idx, 0)
            vel_face = moved_v[face_index(face.face.boundary_index, moved_v.shape[0])]
            lam = self._convective_lambda(vel_face, face=face, dt=dt, dx=dx)

            new_prev: dict[str, Tensor] = {}
            observables["velocity"], new_prev["velocity"] = (
                self._update_face_observable(
                    observables["velocity"],
                    face=face,
                    lam=lam,
                    prev_face=prev.get("velocity"),
                )
            )
            observables[mass], new_prev[mass] = self._update_face_observable(
                observables[mass],
                face=face,
                lam=lam,
                prev_face=prev.get(mass),
            )
            # An isothermal physics' temperature is one constant per sample, not a
            # field: there is no face of it to advect.
            temp = observables.get("temperature")
            if (
                isinstance(temp, torch.Tensor)
                and temp.shape[2:] == observables[mass].shape[2:]
            ):
                observables["temperature"], new_prev["temperature"] = (
                    self._update_face_observable(
                        temp,
                        face=face,
                        lam=lam,
                        prev_face=prev.get("temperature"),
                    )
                )
            self._hist[face.cache_key] = new_prev

        spatial_shape = tuple(dists[mass_label].shape[2:])
        feqs = solve_planes(
            solver,
            mass_label,
            observables,
            active,
            spatial_shape=spatial_shape,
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

        if (energy_label := solver.thermal_label()) is not None:
            geqs = solve_planes(
                solver,
                energy_label,
                observables,
                active,
                spatial_shape=spatial_shape,
                windowed=True,
                like=None,
                region=None,
                context=ctx,
            )
            dists[energy_label] = replace_faces_from_equilibria(
                dists[energy_label], geqs, active
            )

        return fields

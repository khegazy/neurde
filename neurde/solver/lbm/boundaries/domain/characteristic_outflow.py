# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Characteristic (LODI and CBC) outflow face for thermal LBM.

The face advances its observables with modulated characteristic amplitudes. The amplitudes
either annihilate the incoming waves or relax the pressure (Poinsot–Lele RELAX [@Poinsot1992]).
``rhs=cbc`` or ``rhs=cbc_relax`` adds the inviscid transverse Euler terms.
``viscous=True`` adds the finite-difference viscous term ``V`` (the CBC with ``V``
[@Klass2024], the D2Q9 finite-difference path). The face then enforces the target observables on the
**unknown** (inward) populations by learned closure and NEEP.

The face does not use the post-stream face moments from ``compute_observables`` as the
LODI state, because unknown channels wrap under the gather stream. It seeds the CBC node
from the first interior observables, with one-sided differences to the second interior node.

A full-face equilibrium overwrite is available but reflects acoustics. The default is
``enforce=neep_unknown``. The viscous CBC term ``V`` uses face finite-difference
Laplacians (``viscous=True``). A mesoscopic heat-flux ``V`` needs multi-speed moments.

The YAML ``type: characteristic_outflow`` selects this class. Each face type has its own
file under ``domain/``. The wave algebra is in ``lodi.py``, which this file imports, so
the algebra needs no solver.

References:
    - [@Klass2024]: The CBC for thermal LBM and its viscous term ``V``.
    - [@Poinsot1992]: The relaxation law of the incoming acoustic wave.
    - [@Lodato2008]
"""

from __future__ import annotations

from collections.abc import MutableMapping, Sequence
from typing import TYPE_CHECKING, ClassVar

import torch

from neurde.fields import Fields
from neurde.io.rollout.geometry_metadata import BoundaryDisplayStyle
from neurde.solver.lbm.boundaries.base import BaseBoundary
from neurde.solver.lbm.boundaries.boundary_ops import (
    face_index,
    face_plane,
    interior_index,
    replace_movedim_face,
    second_interior_index,
    solve_planes,
)
from neurde.solver.lbm.boundaries.domain.lodi import (
    LodiState,
    NormalGradients,
    ViscousTerms,
    acoustic_speed,
    cbc_rhs,
    euler_advance_state,
    lodi_rhs,
    modulate_incoming,
    pressure_from_eos,
    rk4_advance_state,
    temperature_from_eos,
    transverse_euler,
    viscous_rhs_fd,
    wave_amplitudes,
)
from neurde.solver.lbm.boundaries.domain_face import (
    DomainFaceRef,
    owned_domain_faces,
)
from neurde.solver.lbm.boundaries.parameter_resolvers import (
    OpenFaceLatticeContext,
    reference_ideal_gas_pressure,
    reference_length_in_cells,
    resolve_kinematic_viscosity_lattice,
    resolve_open_face_lattice_context,
)
from neurde.solver.lbm.boundaries.registry import register_lbm_boundary
from neurde.utils.differences import (
    CENTRAL_WEIGHTS,
    SECOND_CENTRAL_WEIGHTS,
    weighted_difference,
    weighted_second_difference,
    wrapped_read,
)

if TYPE_CHECKING:
    from neurde.context.numeric import Numeric
    from neurde.lattice.lattice import Lattice
    from neurde.solver.lbm.solver import LBMSolver
    from neurde.solver.lbm.stream.fixed.standard import StandardStream

_RHS_MODES = frozenset({"lodi", "lodi_relax", "cbc", "cbc_relax"})
_ADVANCE_MODES = frozenset({"euler", "rk4"})
_ENFORCE_MODES = frozenset({"neep_unknown", "neep", "equilibrium"})

Tensor = torch.Tensor


def _normal_derivative(
    face: Tensor,
    interior: Tensor,
    *,
    bnd: int,
    dx: float,
    eps: float,
) -> Tensor:
    """First-order ``∂/∂x_axis`` at the face (cartesian)."""
    inv = 1.0 / max(dx, eps)
    if bnd == 1:
        return (face - interior) * inv
    return (interior - face) * inv


def _tangential_derivative(field: Tensor, *, dy: float, eps: float) -> Tensor:
    """Centered tangential derivative on a face plane (periodic wrap)."""
    return weighted_difference(field, CENTRAL_WEIGHTS, wrapped_read) / max(dy, eps)


def apply_mesoscopic_dirichlet(
    F_face: Tensor,
    Feq_face: Tensor,
    *,
    F_interior: Tensor | None,
    Feq_interior: Tensor | None,
    unknown: Tensor,
    enforce: str,
    device: torch.device | None = None,
) -> Tensor:
    """
    Return the face populations after the mesoscopic Dirichlet closure.

    The ``enforce`` mode selects the closure. ``equilibrium`` replaces the whole face
    with ``Feq_face``, which reflects acoustics. ``neep`` sets
    ``Feq_face + (F_int - Feq_int)`` on all channels. ``neep_unknown`` applies NEEP on
    the unknown channels only and keeps the streamed known channels.

    Args:
        F_face: Populations of the face plane, shape ``(B, Q, *face)``.
        Feq_face: Equilibrium of the target observables on the face, same shape as
            ``F_face``.
        F_interior: Populations of the first interior plane, same shape. ``None`` is
            valid only for ``equilibrium``.
        Feq_interior: Equilibrium of the observables of the first interior plane, same shape.
            ``None`` is valid only for ``equilibrium``.
        unknown: Indices of the channels that point into the domain.
        enforce: The closure: ``equilibrium``, ``neep`` or ``neep_unknown``.
        device: Device of the index tensor. ``None`` takes the device of ``F_face``.

    Returns:
        The new face plane, shape ``(B, Q, *face)``.

    Raises:
        RuntimeError: If ``enforce`` needs the interior plane and ``F_interior`` or
            ``Feq_interior`` is ``None``.
        ValueError: If ``enforce`` is not one of the three modes.
    """
    if enforce == "equilibrium":
        return Feq_face
    if F_interior is None or Feq_interior is None:
        raise RuntimeError(f"enforce={enforce!r} requires interior F and Feq")
    neep = Feq_face + (F_interior - Feq_interior)
    if enforce == "neep":
        return neep
    if enforce == "neep_unknown":
        out = F_face.clone()
        index_device = device if device is not None else F_face.device
        unk = unknown.to(device=index_device, dtype=torch.long)
        if unk.numel():
            out[:, unk] = neep[:, unk]
        return out
    raise ValueError(f"unknown enforce mode {enforce!r}")


@register_lbm_boundary("characteristic_outflow")
class CharacteristicOutflow(BaseBoundary):
    """
    Characteristic (LODI or CBC) outflow on selected domain faces.

    Args:
        N_spatial_dims: Number of spatial axes.
        dimensions: Axis index of each face. A negative index counts from the last axis.
        boundaries: Side of each face, parallel to ``dimensions``. 0 is low and 1 is
            high.
        numeric: The run's precision and device.
        rhs: ``lodi`` or ``cbc`` annihilates the incoming waves. ``lodi_relax`` or
            ``cbc_relax`` relaxes the incoming acoustic wave with the Poinsot–Lele law
            ``L₁ = K (p - p_∞)``. The ``cbc`` modes add the transverse term ``T``. Set
            ``viscous=True`` for the finite-difference term ``V`` (full CBC). The face
            lower-cases the value. Default ``lodi``.
        advance: Time advance of the face observables: ``euler`` (one right-hand-side
            evaluation) or ``rk4``. Default ``euler``.
        enforce: Mesoscopic Dirichlet closure: ``neep_unknown``, ``neep`` or
            ``equilibrium``. Default ``neep_unknown``.
        p_inf: Far-field pressure ``p_∞`` for RELAX, in solver (lattice) units. ``None``
            takes ``ρ_ref R T_ref`` of the reference state of the physics.
        relax_sigma: Poinsot–Lele ``σ`` in ``K = σ (1 - Ma²) c / L``. Default 0.25.
        relax_length: Reference length ``L`` in ``K``, in cells. ``None`` takes the
            ``reference.length`` of the physics (case units) over the length that one
            lattice unit measures. If the physics states none, it takes the face-normal
            extent of the domain.
        viscous: If true and ``rhs`` is a ``cbc`` mode, add the finite-difference
            viscous term ``V`` (the CBC-FD path for D2Q9 [@Klass2024]). The face freezes it at the
            start of each face time step. Default false.

    Raises:
        ValueError: If an entry of ``boundaries`` is not 0 or 1, or if ``rhs``,
            ``advance`` or ``enforce`` names an unsupported mode.
    """

    DISPLAY: ClassVar[BoundaryDisplayStyle] = BoundaryDisplayStyle(
        key="characteristic_outflow",
        label="characteristic outflow",
        color="#72B7B2",
    )

    def __init__(
        self,
        N_spatial_dims: int,
        dimensions: Sequence[int],
        boundaries: Sequence[int],
        numeric: Numeric,
        rhs: str = "lodi",
        advance: str = "euler",
        enforce: str = "neep_unknown",
        p_inf: float | None = None,
        relax_sigma: float = 0.25,
        relax_length: float | None = None,
        viscous: bool = False,
    ) -> None:
        super().__init__(N_spatial_dims, dimensions, boundaries, numeric)
        for bnd in boundaries:
            if bnd not in (0, 1):
                raise ValueError(f"boundaries entries must be 0 or 1; got {bnd!r}")
        rhs = rhs.lower()
        advance = advance.lower()
        enforce = enforce.lower()
        if rhs not in _RHS_MODES:
            raise ValueError(
                f"unsupported CharacteristicOutflow rhs {rhs!r}; "
                f"use one of {sorted(_RHS_MODES)}"
            )
        if advance not in _ADVANCE_MODES:
            raise ValueError(
                f"unsupported CharacteristicOutflow advance {advance!r}; "
                f"use one of {sorted(_ADVANCE_MODES)}"
            )
        if enforce not in _ENFORCE_MODES:
            raise ValueError(
                f"unsupported CharacteristicOutflow enforce {enforce!r}; "
                f"use one of {sorted(_ENFORCE_MODES)}"
            )
        self.rhs = rhs
        self.advance = advance
        self.enforce = enforce
        self.p_inf = p_inf
        self.relax_sigma = relax_sigma
        self.relax_length = relax_length
        self.viscous = viscous
        self._use_relax = rhs.endswith("_relax")
        self._use_cbc = rhs.startswith("cbc")
        self._use_viscous = self.viscous and self._use_cbc
        self._open_face_ctx: OpenFaceLatticeContext | None = None
        self._reference_relax_length: float | None = None

    def refresh_from_solver(self, solver: LBMSolver) -> None:
        """
        Read the lattice context and, for RELAX, the reference length in cells.

        Args:
            solver: The live solver.
        """
        self._open_face_ctx = resolve_open_face_lattice_context(
            solver, context="CharacteristicOutflow"
        )
        if self._use_relax and self.relax_length is None:
            self._reference_relax_length = reference_length_in_cells(
                solver, context="CharacteristicOutflow"
            )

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

    def _lodi_update_face_observables(
        self,
        *,
        face: DomainFaceRef,
        density_i: Tensor,
        density_i2: Tensor,
        vel_i: Tensor,
        vel_i2: Tensor,
        temp_i: Tensor,
        temp_i2: Tensor,
        dt: float,
        dx: float,
        dy: float,
        gamma: float,
        R_specific: float,
        p_inf: float,
        relax_length: float,
        nu: float = 0.0,
        prandtl: float = 1.0,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Return the advanced ``(density, velocity, temperature)`` face planes."""
        # Seed LODI from the first interior node, difference against the second
        # interior node, and write the advanced observables onto the face for learned closure.
        n_out = face.n_out
        axis = face.face.axis
        bnd = face.face.boundary_index
        n_dim = vel_i.shape[1]
        t_axes = [a for a in range(n_dim) if a != axis]
        if not t_axes:
            raise RuntimeError("CharacteristicOutflow LODI requires ≥2 velocity comps")
        t_axis = t_axes[0]

        def _sq(x: Tensor) -> Tensor:
            return x[:, 0] if x.shape[1] == 1 else x

        rho_i = _sq(density_i)
        rho_i2 = _sq(density_i2)
        T_i = _sq(temp_i)
        T_i2 = _sq(temp_i2)
        p_i = _sq(pressure_from_eos(density_i, temp_i, R_specific=R_specific))
        p_i2 = _sq(pressure_from_eos(density_i2, temp_i2, R_specific=R_specific))
        un_i = n_out * vel_i[:, axis]
        un_i2 = n_out * vel_i2[:, axis]
        ut_i = vel_i[:, t_axis]
        ut_i2 = vel_i2[:, t_axis]

        seed = LodiState(density=rho_i, u_n=un_i, u_t=ut_i, pressure=p_i)
        interior2 = LodiState(density=rho_i2, u_n=un_i2, u_t=ut_i2, pressure=p_i2)

        eps = self.numeric.eps

        viscous: ViscousTerms | None = None
        if self._use_viscous and nu > 0.0:
            inv_dx2 = 1.0 / max(dx * dx, eps)
            inv_dy2 = 1.0 / max(dy * dy, eps)

            def _lap_face_seed(phi_i: Tensor, phi_i2: Tensor) -> Tensor:
                d2n = 2.0 * (phi_i2 - phi_i) * inv_dx2
                d2t = (
                    weighted_second_difference(
                        phi_i, SECOND_CENTRAL_WEIGHTS, wrapped_read
                    )
                    * inv_dy2
                )
                return d2n + d2t

            viscous = viscous_rhs_fd(
                density=rho_i,
                lap_un=_lap_face_seed(un_i, un_i2),
                lap_ut=_lap_face_seed(ut_i, ut_i2),
                lap_T=_lap_face_seed(T_i, T_i2),
                d_un_n=n_out * _normal_derivative(un_i, un_i2, bnd=bnd, dx=dx, eps=eps),
                d_ut_n=n_out * _normal_derivative(ut_i, ut_i2, bnd=bnd, dx=dx, eps=eps),
                d_un_t=_tangential_derivative(un_i, dy=dy, eps=eps),
                d_ut_t=_tangential_derivative(ut_i, dy=dy, eps=eps),
                nu=nu,
                prandtl=prandtl,
                gamma=gamma,
                R_specific=R_specific,
            )

        def _rhs(state: LodiState) -> LodiState:
            state = state.clamp_positive()
            grads = NormalGradients(
                d_rho_n=n_out
                * _normal_derivative(
                    state.density, interior2.density, bnd=bnd, dx=dx, eps=eps
                ),
                d_un_n=n_out
                * _normal_derivative(state.u_n, interior2.u_n, bnd=bnd, dx=dx, eps=eps),
                d_ut_n=n_out
                * _normal_derivative(state.u_t, interior2.u_t, bnd=bnd, dx=dx, eps=eps),
                d_p_n=n_out
                * _normal_derivative(
                    state.pressure, interior2.pressure, bnd=bnd, dx=dx, eps=eps
                ),
            )
            c = acoustic_speed(state.density, state.pressure, gamma=gamma)
            L = modulate_incoming(
                wave_amplitudes(state, grads, c=c),
                state,
                c=c,
                n_out=n_out,
                relax=self._use_relax,
                p_inf=p_inf,
                sigma=self.relax_sigma,
                length=relax_length,
            )
            if not self._use_cbc:
                return lodi_rhs(state, L, c=c)
            transverse = transverse_euler(
                state,
                d_rho_t=_tangential_derivative(state.density, dy=dy, eps=eps),
                d_un_t=_tangential_derivative(state.u_n, dy=dy, eps=eps),
                d_ut_t=_tangential_derivative(state.u_t, dy=dy, eps=eps),
                d_p_t=_tangential_derivative(state.pressure, dy=dy, eps=eps),
                gamma=gamma,
            )
            return cbc_rhs(state, L, transverse, c=c, viscous=viscous)

        if self.advance == "euler":
            advanced = euler_advance_state(seed, _rhs(seed), dt).clamp_positive()
        elif self.advance == "rk4":
            advanced = rk4_advance_state(seed, _rhs, dt).clamp_positive()
        else:
            raise RuntimeError(f"unhandled advance {self.advance!r}")

        dens_out = density_i.clone()
        dens_out[:, 0] = advanced.density
        temp_out = temp_i.clone()
        temp_out[:, 0] = temperature_from_eos(
            advanced.density, advanced.pressure, R_specific=R_specific
        )
        vel_out = vel_i.clone()
        vel_out[:, axis] = n_out * advanced.u_n
        vel_out[:, t_axis] = advanced.u_t
        for a in t_axes[1:]:
            vel_out[:, a] = vel_i[:, a]
        return dens_out, vel_out, temp_out

    def _enforce_dist(
        self,
        dists: MutableMapping[str, Tensor],
        label: str,
        eq_field: Tensor,
        *,
        face: DomainFaceRef,
        lattice: Lattice,
    ) -> None:
        unknown = lattice.inflow_channels(face.face.axis, face.n_out)
        F_face = face_plane(dists[label], face.dim_idx, face.face.boundary_index)
        # ``eq_field`` is a slab of two planes (see ``plane_positions``), even on an axis
        # of one cell, where both planes are the face.
        moved_eq = torch.movedim(eq_field, face.dim_idx, 0)
        Feq_face = moved_eq[face_index(face.face.boundary_index, moved_eq.shape[0])]
        if Feq_face.shape != F_face.shape:
            Feq_face = Feq_face.expand_as(F_face)
        F_int = Feq_int = None
        if self.enforce != "equilibrium":
            moved = torch.movedim(dists[label], face.dim_idx, 0)
            int_idx = interior_index(face.face.boundary_index, moved.shape[0])
            F_int = moved[int_idx]
            Feq_int = moved_eq[
                interior_index(face.face.boundary_index, moved_eq.shape[0])
            ]
            if Feq_int.shape != F_int.shape:
                Feq_int = Feq_int.expand_as(F_int)
        F_new = apply_mesoscopic_dirichlet(
            F_face,
            Feq_face,
            F_interior=F_int,
            Feq_interior=Feq_int,
            unknown=unknown,
            enforce=self.enforce,
            device=self.numeric.device,
        )
        dists[label] = replace_movedim_face(
            dists[label], face.dim_idx, face.face.boundary_index, F_new
        )

    def __call__(self, solver: LBMSolver, fields: Fields) -> Fields:
        """Advance the observables on each owned face and enforce its populations."""
        dists = fields.dists
        observables = fields.observables

        active = owned_domain_faces(self, solver)
        if not active:
            return fields

        if "temperature" not in observables or not isinstance(
            observables["temperature"], torch.Tensor
        ):
            raise RuntimeError(
                "CharacteristicOutflow requires a temperature tensor in observables"
            )

        ctx = "CharacteristicOutflow"
        face_ctx = self._open_face_ctx
        if face_ctx is None:
            raise RuntimeError(
                f"{ctx}: open-face lattice context missing: refresh_from_solver has not run"
            )
        lattice = face_ctx.lattice
        dt = face_ctx.dt
        dx_t = face_ctx.dx_t
        gamma = face_ctx.gamma
        R_specific = face_ctx.R_specific
        energy_label = solver.thermal_label()
        nu = resolve_kinematic_viscosity_lattice(
            solver, observables, viscous=self._use_viscous, context=ctx
        )
        prandtl = face_ctx.prandtl if self._use_viscous else 0.0

        if self.p_inf is not None:
            p_inf = self.p_inf
        elif self._use_relax:
            p_inf = reference_ideal_gas_pressure(solver, context=ctx)
        else:
            p_inf = 0.0

        for face in active:
            dx = dx_t[face.face.axis] if face.face.axis < len(dx_t) else dx_t[0]
            t_axes = [a for a in range(face.n_spatial_dims) if a != face.face.axis]
            t0 = t_axes[0] if t_axes else 0
            dy = dx_t[t0] if t0 < len(dx_t) else dx_t[0]

            moved_d = torch.movedim(observables["density"], face.dim_idx, 0)
            int_idx = interior_index(face.face.boundary_index, moved_d.shape[0])
            int2_idx = second_interior_index(face.face.boundary_index, moved_d.shape[0])

            if self.relax_length is not None:
                relax_length = self.relax_length
            elif self._use_relax and self._reference_relax_length is not None:
                relax_length = self._reference_relax_length
            else:
                relax_length = moved_d.shape[0]

            moved_v = torch.movedim(observables["velocity"], face.dim_idx, 0)
            moved_t = torch.movedim(observables["temperature"], face.dim_idx, 0)
            dens_new, vel_new, temp_new = self._lodi_update_face_observables(
                face=face,
                density_i=moved_d[int_idx],
                density_i2=moved_d[int2_idx],
                vel_i=moved_v[int_idx],
                vel_i2=moved_v[int2_idx],
                temp_i=moved_t[int_idx],
                temp_i2=moved_t[int2_idx],
                dt=dt,
                dx=dx,
                dy=dy,
                gamma=gamma,
                R_specific=R_specific,
                p_inf=p_inf,
                relax_length=relax_length,
                nu=nu,
                prandtl=prandtl,
            )
            observables["density"] = replace_movedim_face(
                observables["density"], face.dim_idx, face.face.boundary_index, dens_new
            )
            observables["velocity"] = replace_movedim_face(
                observables["velocity"], face.dim_idx, face.face.boundary_index, vel_new
            )
            observables["temperature"] = replace_movedim_face(
                observables["temperature"],
                face.dim_idx,
                face.face.boundary_index,
                temp_new,
            )

        # Each face with the plane inward of it: what is enforced reads both.
        mass_label = solver.physics.populations.mass_label
        spatial_shape = tuple(dists[mass_label].shape[2:])
        feqs = solve_planes(
            solver,
            mass_label,
            observables,
            active,
            spatial_shape=spatial_shape,
            slab=True,
            windowed=False,
            like=fields,
            region="characteristic",
            context=ctx,
        )
        for face, feq in zip(active, feqs):
            self._enforce_dist(dists, mass_label, feq, face=face, lattice=lattice)

        if energy_label is not None:
            geqs = solve_planes(
                solver,
                energy_label,
                observables,
                active,
                spatial_shape=spatial_shape,
                slab=True,
                windowed=True,
                like=None,
                region=None,
                context=ctx,
            )
            for face, geq in zip(active, geqs):
                self._enforce_dist(dists, energy_label, geq, face=face, lattice=lattice)

        return fields

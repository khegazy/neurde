# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
r"""
Density or pressure Dirichlet outlet, by non-equilibrium extrapolation.

After streaming, the face rebuilds the populations that would come in through a flat
domain face. Each one is the equilibrium at the prescribed mass and the velocity of the
first interior node. It adds the departure of that interior node from its own
equilibrium. This is [@Guo2002c, Eq. 20]. It applies the extrapolation of [@Chen1996] to the
non-equilibrium part only:

.. math::

    f_{\alpha}(A) = f_{\alpha}^{\mathrm{eq}}(\rho_b, \vec u_E)
      + \big[f_{\alpha}(E) - f_{\alpha}^{\mathrm{eq}}(\rho_E, \vec u_E)\big],
      \qquad \alpha \in \text{populations entering through the face.}

The face node collides with a relaxation time of at least ``tau_floor``
(``neurde.constants.PRESSURE_OUTLET_TAU_FLOOR``). Below :math:`\tau \approx 0.506` the
inlet-outlet channel grows a grid-scale mode that the extrapolation alone does not stop.
One stiffer node does stop it (``docs/lattice-boltzmann/domain-boundaries.qmd``,
"Pressure outlet").

Geometric corners of the outlet face (non-periodic transverse edges) default to a full
equilibrium reset. The expanded unknown set then needs no separate multi-face algebra.

The YAML ``type: pressure_outlet`` selects this class. Each face type has its own file
under ``domain/``, and the package ``__init__`` imports it.

References:
- [@Chen1996]: the extrapolation of the boundary populations.
- [@Guo2002c, Eq. 20]: the non-equilibrium extrapolation of the pressure boundary.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, ClassVar

import torch

from neurde.constants import PRESSURE_OUTLET_TAU_FLOOR
from neurde.fields import Fields
from neurde.io.rollout.geometry_metadata import BoundaryDisplayStyle
from neurde.physics_schemes.common.capabilities import StatedByPressure
from neurde.solver.lbm.boundaries.base import BaseBoundary
from neurde.solver.lbm.boundaries.boundary_ops import (
    extrapolate_unknown_channels,
    face_index,
    face_porosity,
    fill_movedim_face,
    interior_index,
    outward_normal_sign,
    reference_mass,
    replace_movedim_face,
    solve_planes,
)
from neurde.solver.lbm.boundaries.parameter_resolvers import (
    require_integer_lattice,
)
from neurde.solver.lbm.boundaries.registry import register_lbm_boundary

if TYPE_CHECKING:
    from neurde.context.numeric import Numeric
    from neurde.lattice.lattice import Lattice
    from neurde.solver.lbm.solver import LBMSolver
    from neurde.solver.lbm.stream.fixed.standard import StandardStream

_CORNER_MODES = frozenset({"equilibrium", "face"})


@register_lbm_boundary("pressure_outlet")
class PressureOutlet(BaseBoundary):
    """
    Open face with a prescribed mass or pressure, by extrapolation.

    The populations that enter through the face are the equilibrium at the face's mass
    and the interior node's velocity, plus the interior node's non-equilibrium part.
    That part is the post-stream populations less their own equilibrium. The face
    imposes the pressure. The velocity and the stress are the interior's. The face node
    then collides with a relaxation time of at least ``tau_floor``. The stability
    analysis, the accuracy measured against Poiseuille flow, and the limits are in
    ``docs/lattice-boltzmann/domain-boundaries.qmd``.

    Args:
        N_spatial_dims: Number of spatial axes.
        dimensions: Axis index of each face. A negative index counts from the last axis.
        boundaries: Side of each face, parallel to ``dimensions``. 0 is low and 1 is
            high.
        numeric: The run's precision and device.
        mass: Mass of the outlet in the physical (initial-condition) frame. It is the
            mass observable of the physics: the density, or the depth for shallow water.
            The face accepts either ``mass`` or ``pressure``, not both. If the case
            gives neither, the face rests at the rest state of the physics where it has
            one (``BasePhysics.rest_observables``). That state is the mass and the
            temperature of the quiet medium at each face cell. A medium that varies
            along the face is not forced to one value. Otherwise the face takes the mass
            of the initial condition, or the reference mass of the physics.
        pressure: Outlet pressure. The face converts it to a density with the equation
            of state of the physics (``p = R ρ T``, or ``p = ρ c_s²`` when isothermal).
            A physics with no pressure to state (shallow water) refuses it.
        temperature: Face temperature in the physical frame. ``None`` takes the
            temperature of the rest state when the face rests at one. Otherwise it takes
            the temperature of the initial condition when the case has one. Else it
            takes the mean temperature on the first interior plane.
        tau_floor: Lower bound of the relaxation time ``τ = ½ + ν / c_s²`` of the
            populations at the face node. Default 0.55. A collision faster than that is
            slowed on that one node, so its shear viscosity there is
            ``c_s² (tau_floor - ½)`` where the run's is smaller. A value of 0.5 leaves
            the node as it is.
        corner_mode: ``equilibrium`` resets the geometric corners of the face to the
            learned closure equilibria. ``face`` applies the flat-face unknown set at the corners
            too. Default ``equilibrium``.
        periodic_dimensions: Axes that the face treats as periodic when it classifies
            geometric corners. ``None`` takes the axes that the stream of the solver
            wraps.

    Raises:
        ValueError: If an entry of ``boundaries`` is not 0 or 1. The same error follows
            from a ``mass`` together with a ``pressure``, from a ``tau_floor`` below
            0.5, and from a ``corner_mode`` that is neither ``equilibrium`` nor
            ``face``.
    """

    holds_in_a_medium: ClassVar[bool] = True

    DISPLAY: ClassVar[BoundaryDisplayStyle] = BoundaryDisplayStyle(
        key="pressure_outlet",
        label="pressure outlet",
        color="#4C78A8",
    )
    open_state: ClassVar[bool] = True

    def __init__(
        self,
        N_spatial_dims: int,
        dimensions: Sequence[int],
        boundaries: Sequence[int],
        numeric: Numeric,
        mass: float | None = None,
        pressure: float | None = None,
        temperature: float | None = None,
        tau_floor: float = PRESSURE_OUTLET_TAU_FLOOR,
        corner_mode: str = "equilibrium",
        periodic_dimensions: list[int] | None = None,
    ) -> None:
        super().__init__(N_spatial_dims, dimensions, boundaries, numeric)
        for bnd in boundaries:
            if bnd not in (0, 1):
                raise ValueError(f"boundaries entries must be 0 or 1; got {bnd!r}")
        if mass is not None and pressure is not None:
            raise ValueError(
                "PressureOutlet accepts a mass or a pressure, not both "
                f"(got mass={mass!r}, pressure={pressure!r})"
            )
        if tau_floor < 0.5:
            raise ValueError(f"tau_floor must be at least 1/2; got {tau_floor!r}")
        mode = corner_mode.lower()
        if mode not in _CORNER_MODES:
            raise ValueError(
                f"unsupported corner_mode {corner_mode!r}; "
                f"use one of {sorted(_CORNER_MODES)}"
            )
        self.mass = mass
        self.pressure = pressure
        self.temperature = temperature
        self.collision_tau_floor = tau_floor
        self.corner_mode = mode
        self.periodic_dimensions = (
            None if periodic_dimensions is None else frozenset(periodic_dimensions)
        )
        self._lattice: Lattice | None = None

    def refresh_from_solver(self, solver: LBMSolver) -> None:
        """
        Read the velocity set of the solver.

        The method reads the lattice through ``require_integer_lattice``, which raises
        ``RuntimeError`` for a solver without a velocity set.

        Args:
            solver: The live solver.
        """
        self._lattice = require_integer_lattice(solver, context="PressureOutlet")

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

    def _resolve_mass(
        self,
        solver: LBMSolver,
        *,
        temperature_n: torch.Tensor,
        porosity: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        Return the face density, from the mass or the pressure the face states.

        A given pressure converts to the density of the fluid. The face holds the mass per
        bulk volume, so in a medium ``porosity`` scales the density (the pore variables),
        and a stated mass is a superficial density that converts to them.

        Args:
            solver: The LBM solver.
            temperature_n: Face temperature, in the solver's frame.
            porosity: Porosity of the face plane. ``None`` when the case has no medium.

        Returns:
            The face density, in the solver's frame.

        Raises:
            NotImplementedError: If the face states a pressure and the physics has no
                density-from-pressure relation.
        """
        if self.mass is None and self.pressure is not None:
            physics = solver.physics
            if not isinstance(physics, StatedByPressure):
                raise NotImplementedError(
                    f"{type(physics).__name__} has no density-from-pressure relation"
                )
            p_n = solver.scalar_to("pressure", self.pressure)
            density = physics.get_density(p_n, temperature_n)
            return density if porosity is None else porosity * density
        stated = reference_mass(solver, self.mass)
        if porosity is None:
            return stated
        porous = solver.porous
        assert porous is not None
        return porous.pore_variables(stated, torch.zeros_like(stated), porosity)[0]

    def _resolve_temperature(
        self,
        solver: LBMSolver,
        *,
        interior_temp: torch.Tensor | None,
    ) -> torch.Tensor:
        if self.temperature is not None:
            return solver.scalar_to("temperature", self.temperature)
        ic = solver.context.initial_conditions
        if "temperature" in ic:
            return solver.scalar_to("temperature", ic["temperature"])
        if interior_temp is not None:
            return interior_temp.mean().reshape(())
        raise ValueError(
            "PressureOutlet needs a temperature: set one on the face, state one in the "
            "initial conditions, or step a carrier that records one"
        )

    @staticmethod
    def _rest_face(
        field: torch.Tensor, observable: torch.Tensor, dim_idx: int, bnd: int
    ) -> torch.Tensor:
        """Return the face plane of a rest field, shaped like that of ``observable``."""
        moved = torch.movedim(field, dim_idx, 0)
        plane = (
            moved[0] if moved.shape[0] == 1 else moved[face_index(bnd, moved.shape[0])]
        )
        return plane.expand_as(torch.movedim(observable, dim_idx, 0)[0])

    def _face_corner_mask(
        self,
        face_field: torch.Tensor,
        *,
        face_axis: int,
        periodic_axes: frozenset[int],
    ) -> torch.Tensor:
        """
        Return the boolean mask of the geometric corners of a face plane.

        Transverse axes in ``periodic_axes`` are skipped, because wrapped faces have no
        physical corners.

        Args:
            face_field: Populations of the face plane, shape ``(B, Q, *face)``.
            face_axis: Axis of the face normal.
            periodic_axes: Axes that the mask treats as periodic.

        Returns:
            The mask, shape ``(*face)``, true at the corners.
        """
        ndim = self.N_spatial_dims
        face_spatial = tuple(face_field.shape[2:])
        mask = torch.zeros(face_spatial, dtype=torch.bool, device=self.numeric.device)
        if not face_spatial:
            return mask
        local = 0
        for ax in range(ndim):
            if ax == face_axis:
                continue
            if ax in periodic_axes:
                local += 1
                continue
            n = face_spatial[local]
            if n <= 0:
                local += 1
                continue
            slicer: list[slice | int] = [slice(None)] * len(face_spatial)
            slicer[local] = 0
            mask[tuple(slicer)] = True
            if n > 1:
                slicer[local] = n - 1
                mask[tuple(slicer)] = True
            local += 1
        return mask

    def _apply_corner_equilibrium(
        self,
        face_field: torch.Tensor,
        eq_face: torch.Tensor,
        *,
        face_axis: int,
        periodic_axes: frozenset[int],
    ) -> torch.Tensor:
        if self.corner_mode != "equilibrium":
            return face_field
        face_spatial = tuple(face_field.shape[2:])
        corners = self._face_corner_mask(
            face_field, face_axis=face_axis, periodic_axes=periodic_axes
        )
        if not bool(corners.any()):
            return face_field
        # Broadcast ( *face ) → (1, 1, *face) for (B, Q, *face).
        m = corners.view(1, 1, *face_spatial)
        return torch.where(m, eq_face, face_field)

    def __call__(self, solver: LBMSolver, fields: Fields) -> Fields:
        """Rebuild the unknown populations on each owned face."""
        dists = fields.dists
        observables = fields.observables

        owned_faces = list(self.iter_owned_face_refs(solver))
        if not owned_faces:
            return fields

        lattice = self._lattice
        if lattice is None:
            raise RuntimeError(
                "PressureOutlet: lattice missing: refresh_from_solver has not run"
            )
        periodic = (
            self.periodic_dimensions
            if self.periodic_dimensions is not None
            else solver.transport.periodic_axes
        )
        energy_label = solver.thermal_label()
        physics = solver.physics
        mass_label = physics.populations.mass_label
        key = physics.populations.mass_observable
        rest = (
            physics.rest_observables(fields)
            if physics is not None and self.mass is None and self.pressure is None
            else None
        )

        spatial_shape = tuple(dists[mass_label].shape[2:])
        for ref in owned_faces:
            dim_idx = ref.dim_idx
            axis = ref.face.axis
            bnd = ref.face.boundary_index
            n_out = outward_normal_sign(bnd)
            unknown = lattice.inflow_channels(axis, n_out)
            if unknown.numel() == 0:
                continue

            moved_v = torch.movedim(observables["velocity"], dim_idx, 0)
            interior_velocity = moved_v[interior_index(bnd, moved_v.shape[0])]

            temp = observables.get("temperature")
            interior_temp = None
            if isinstance(temp, torch.Tensor) and temp.ndim >= 3:
                moved_t = torch.movedim(temp, dim_idx, 0)
                interior_temp = moved_t[interior_index(bnd, moved_t.shape[0])]

            if rest is None:
                t_n = self._resolve_temperature(solver, interior_temp=interior_temp)
                rho_n = self._resolve_mass(
                    solver,
                    temperature_n=t_n,
                    porosity=face_porosity(solver, dim_idx, bnd),
                )
                if rho_n.ndim == 0:
                    observables[key] = fill_movedim_face(
                        observables[key], dim_idx, bnd, rho_n
                    )
                else:
                    face = torch.movedim(observables[key], dim_idx, 0)[
                        face_index(bnd, observables[key].shape[dim_idx])
                    ]
                    observables[key] = replace_movedim_face(
                        observables[key], dim_idx, bnd, rho_n.expand_as(face)
                    )
                if isinstance(temp, torch.Tensor) and temp.ndim >= 3:
                    observables["temperature"] = fill_movedim_face(
                        temp, dim_idx, bnd, t_n
                    )
            else:
                observables[key] = replace_movedim_face(
                    observables[key],
                    dim_idx,
                    bnd,
                    self._rest_face(rest[key], observables[key], dim_idx, bnd),
                )
                if isinstance(temp, torch.Tensor) and temp.ndim >= 3:
                    observables["temperature"] = (
                        replace_movedim_face(
                            temp,
                            dim_idx,
                            bnd,
                            self._rest_face(rest["temperature"], temp, dim_idx, bnd),
                        )
                        if self.temperature is None
                        else fill_movedim_face(
                            temp,
                            dim_idx,
                            bnd,
                            self._resolve_temperature(
                                solver, interior_temp=interior_temp
                            ),
                        )
                    )
            # The velocity is the interior's: the one thing the face does not prescribe.
            observables["velocity"] = replace_movedim_face(
                observables["velocity"], dim_idx, bnd, interior_velocity
            )

            # The face with the plane inward of it, as a closure that reads neighbours
            # sees them.
            [feq] = solve_planes(
                solver,
                mass_label,
                observables,
                [ref],
                spatial_shape=spatial_shape,
                slab=True,
                windowed=True,
                like=fields,
                region="pressure_outlet",
                context="PressureOutlet",
            )
            F_new, Feq_face = extrapolate_unknown_channels(
                dists[mass_label], feq, dim_idx=dim_idx, bnd=bnd, unknown=unknown
            )
            F_new = self._apply_corner_equilibrium(
                F_new,
                Feq_face,
                face_axis=axis,
                periodic_axes=periodic,
            )
            dists[mass_label] = replace_movedim_face(
                dists[mass_label], dim_idx, bnd, F_new
            )

            if energy_label is not None:
                [geq] = solve_planes(
                    solver,
                    energy_label,
                    observables,
                    [ref],
                    spatial_shape=spatial_shape,
                    slab=True,
                    windowed=True,
                    like=None,
                    region=None,
                    context="PressureOutlet",
                )
                G_new, Geq_face = extrapolate_unknown_channels(
                    dists[energy_label], geq, dim_idx=dim_idx, bnd=bnd, unknown=unknown
                )
                G_new = self._apply_corner_equilibrium(
                    G_new,
                    Geq_face,
                    face_axis=axis,
                    periodic_axes=periodic,
                )
                dists[energy_label] = replace_movedim_face(
                    dists[energy_label], dim_idx, bnd, G_new
                )

        return fields

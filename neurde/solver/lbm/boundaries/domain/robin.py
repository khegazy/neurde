# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Thermal Robin face condition on the energy population, after Li's M-scheme.

The condition applies to the energy population ``G`` only. Pair it with a momentum face
condition (``Neuman``, ``Inlet`` or another) or with solid walls for ``F``. The face
rebuilds the unknown populations from the post-collision populations
(``dists['G_collided']``). A reaction reads the temperature of the same post-collision
populations
(:meth:`~neurde.physics_schemes.compressible_fluids.physics.CompressibleFluids.get_collided_density_and_temperature`).

The YAML ``type: robin`` selects this class. Each face type has its own file under
``domain/``. The M-scheme helpers are in ``mesoscopic_reconstruction``, which the
obstacle walls share.

References:
    - [@Li2026, Sec. 4.2.2]: the Robin and Neumann condition (M-scheme).
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, ClassVar

import torch

from neurde.fields import Fields
from neurde.io.rollout.geometry_metadata import BoundaryDisplayStyle
from neurde.normalization.units_norm import convert_number
from neurde.solver.lbm.boundaries.base import BaseBoundary
from neurde.solver.lbm.boundaries.boundary_ops import (
    channel_weights,
    face_index,
    interior_index,
    outward_normal_sign,
    replace_movedim_face,
)
from neurde.solver.lbm.boundaries.mesoscopic_reconstruction import (
    flux_shares,
    robin_m_scheme_unknowns,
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


@register_lbm_boundary("robin")
class Robin(BaseBoundary):
    """
    Robin face condition on ``G``, adiabatic by default.

    ``wall_flux`` and ``reaction_rate`` state a flux of temperature (``F`` in
    ``-D dT/dn = F``) in the case's units. The face converts them to lattice units when
    it reads the solver, as the link walls do. What the face adds to ``G`` is the energy
    that this flux carries
    (:meth:`~neurde.physics_schemes.compressible_fluids.physics.CompressibleFluids.energy_population_per_temperature_flux`).
    The face shares it out over the unknown channels in proportion to the lattice
    weights, so the face delivers it whole. See
    ``docs/lattice-boltzmann/obstacle-walls.qmd``, "Robin face and thermal walls".

    Args:
        N_spatial_dims: Number of spatial axes.
        dimensions: Axis index of each face. A negative index counts from the last axis.
        boundaries: Side of each face, parallel to ``dimensions``. 0 is low and 1 is
            high.
        numeric: The run's precision and device.
        wall_flux: Constant flux ``F`` of temperature in ``-D ∂T/∂n = F``, into the
            fluid, in the case's units (temperature times speed). Default 0 is
            adiabatic (Neumann). The face ignores it when ``reaction_rate`` is set.
        reaction_rate: Reaction speed ``k_r`` in the case's units (length per time). If
            set, ``F = k_r (T_eq - T)``, which heats the fluid when it is colder than
            ``T_eq``. ``T`` is the face temperature field (lattice frame). ``None`` uses
            ``wall_flux``.
        equilibrium_temperature: ``T_eq`` in the case's units. The face converts it at
            apply time. Required when ``reaction_rate`` is set.
        face_distance: Li's dimensionless distance ``d`` between the face and the grid
            node, in ``(0, 1]``. Default 0.5 is halfway. A general ``d`` uses the
            M-scheme.

    Raises:
        ValueError: If an entry of ``boundaries`` is not 0 or 1, if ``face_distance`` is
            not in ``(0, 1]``, or if ``reaction_rate`` is set without
            ``equilibrium_temperature``.
    """

    DISPLAY: ClassVar[BoundaryDisplayStyle] = BoundaryDisplayStyle(
        key="robin",
        label="Robin",
        color="#F58518",
        hatch="..",
    )

    def __init__(
        self,
        N_spatial_dims: int,
        dimensions: Sequence[int],
        boundaries: Sequence[int],
        numeric: Numeric,
        wall_flux: float = 0.0,
        reaction_rate: float | None = None,
        equilibrium_temperature: float | None = None,
        face_distance: float = 0.5,
    ) -> None:
        super().__init__(N_spatial_dims, dimensions, boundaries, numeric)
        for bnd in boundaries:
            if bnd not in (0, 1):
                raise ValueError(f"boundaries entries must be 0 or 1; got {bnd!r}")
        d = face_distance
        if not (0.0 < d <= 1.0):
            raise ValueError(f"face_distance must be in (0, 1]; got {face_distance!r}")
        if reaction_rate is not None and equilibrium_temperature is None:
            raise ValueError(
                "Robin with reaction_rate requires equilibrium_temperature"
            )
        self.wall_flux = wall_flux
        self.reaction_rate = reaction_rate
        self.equilibrium_temperature = equilibrium_temperature
        self.face_distance = d
        self._lattice: Lattice | None = None
        self._channel_weights: torch.Tensor | None = None
        # The flux and the speed in lattice units, set by `refresh_from_solver`.
        self._wall_flux_lattice: float | None = None
        self._reaction_rate_lattice: float | None = None

    def refresh_from_solver(self, solver: LBMSolver) -> None:
        """
        Read the velocity set and convert the flux and the rate to lattice units.

        The method refuses a physics with no energy population. It reads the lattice
        through ``require_integer_lattice``, which raises ``RuntimeError`` for a solver
        without a velocity set. It converts ``wall_flux``
        (temperature times speed) and ``reaction_rate`` (speed) from the case's units
        with the table of the run, the conversion of the link walls.

        Args:
            solver: The live solver.

        Raises:
            ValueError: If the physics of ``solver`` has no energy population.
        """
        if solver.physics.populations.energy_label is None:
            raise ValueError(
                "a Robin face sets the heat flux and reaction of the energy "
                f"population, and {type(solver.physics).__name__} has none "
                f"(populations {solver.dist_labels})"
            )
        self._lattice = require_integer_lattice(solver, context="Robin")
        self._channel_weights = channel_weights(self._lattice, None)[0]
        units = solver.context.units
        self._wall_flux_lattice = convert_number(
            units, "temperature_flux", self.wall_flux
        )
        self._reaction_rate_lattice = (
            None
            if self.reaction_rate is None
            else convert_number(units, "velocity", self.reaction_rate)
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

    def __call__(self, solver: LBMSolver, fields: Fields) -> Fields:
        """Rebuild the unknown energy populations on each owned face."""
        dists = fields.dists
        owned_faces = list(self.iter_owned_face_refs(solver))
        if not owned_faces:
            return fields

        lattice = self._lattice
        if lattice is None:
            raise RuntimeError(
                "Robin: lattice missing: refresh_from_solver has not run"
            )
        opposite = lattice.opposite_channels
        populations = solver.physics.populations
        energy = populations.energy_label
        assert energy is not None  # refresh_from_solver refused a physics with none
        collided = [f"{label}_collided" for label in (populations.mass_label, energy)]
        if any(key not in dists for key in collided):
            raise RuntimeError(
                f"Robin reads the post-collision populations (dists{collided}): run it "
                "after the step's collide and stream"
            )
        assert self._channel_weights is not None
        # the physics imports the stream and the forcing, which import the faces
        from neurde.solver.lbm.physics.compressible_fluids import LBMCompressibleFluids

        physics = LBMCompressibleFluids.require(solver.physics, reader="a Robin face")
        collided_density, collided_temperature = (
            physics.get_collided_density_and_temperature(fields)
        )

        wall_flux = self._wall_flux_lattice
        rate = self._reaction_rate_lattice
        if wall_flux is None:
            raise RuntimeError("Robin: units missing: refresh_from_solver has not run")
        reaction = None
        if rate is not None and self.equilibrium_temperature is not None:
            reaction = (
                rate,
                solver.scalar_to("temperature", self.equilibrium_temperature),
            )

        for ref in owned_faces:
            dim_idx = ref.dim_idx
            axis = ref.face.axis
            bnd = ref.face.boundary_index
            n_out = outward_normal_sign(bnd)
            unknown = lattice.inflow_channels(axis, n_out)
            if unknown.numel() == 0:
                continue

            moved_G = torch.movedim(dists[energy], dim_idx, 0)
            face_idx = face_index(bnd, moved_G.shape[0])
            int_idx = interior_index(bnd, moved_G.shape[0])
            G_face = moved_G[face_idx]
            moved_Gc = torch.movedim(dists[collided[1]], dim_idx, 0)

            to_energy = physics.energy_population_per_temperature_flux(
                torch.movedim(collided_density, dim_idx, 0)[face_idx]
            )

            if reaction is not None:
                rate, t_eq_lat = reaction
                T_face = torch.movedim(collided_temperature, dim_idx, 0)[face_idx]
                delta = rate * (t_eq_lat - T_face)
            else:
                delta = wall_flux

            G_new = robin_m_scheme_unknowns(
                G_face,
                collided_face=moved_Gc[face_idx],
                collided_interior=moved_Gc[int_idx],
                face_distance=self.face_distance,
                unknown=unknown,
                opposite=opposite,
                flux_share=flux_shares(self._channel_weights, unknown),
                delta_flux=delta * to_energy,
            )
            dists[energy] = replace_movedim_face(dists[energy], dim_idx, bnd, G_new)

        return fields

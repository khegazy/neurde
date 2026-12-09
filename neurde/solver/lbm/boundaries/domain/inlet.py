# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Inlet face that prescribes a uniform velocity, mass observable and temperature.

``mass: fixed`` (the default) prescribes the mass observable too. It resets the whole
face to the equilibrium of the three observables. This over-specifies a subsonic face, where
one acoustic characteristic leaves through the face. The pinned mass reflects what comes
out and fights any pressure gradient at the face. A pressure-driven channel then carries
less than the stated flux. The fixed mode is right where every characteristic enters
(supersonic) and for a far-field freestream.

``mass: free`` prescribes the velocity and the temperature and takes the mass from the
first interior node. The face rebuilds the unknown channels from the equilibrium at
those observables plus the departure of the interior from its own equilibrium. This is [@Guo2002c, Eq. 21].
It is the velocity-inlet counterpart of
:class:`~neurde.solver.lbm.boundaries.domain.pressure_outlet.PressureOutlet`.

The YAML ``type: inlet`` selects this class, and its ``mass`` key sets ``mass_mode``.
Each face type has its own file under ``domain/``, and the package ``__init__`` imports
it.

References:
    - [@Guo2002c, Eq. 21]: The non-equilibrium extrapolation of the velocity boundary.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, ClassVar, Literal, override

import torch

from neurde.config.common.boundary_conditions import FaceSpec
from neurde.fields import Fields
from neurde.io.rollout.geometry_metadata import BoundaryDisplayStyle
from neurde.physics_schemes.registry import mass_observable_names
from neurde.solver.lbm.boundaries.base import BaseBoundary
from neurde.solver.lbm.boundaries.boundary_ops import (
    extrapolate_unknown_channels,
    face_index,
    face_porosity,
    fill_movedim_face,
    interior_index,
    outward_normal_sign,
    replace_faces_from_equilibria,
    replace_movedim_face,
    solve_planes,
)
from neurde.solver.lbm.boundaries.domain_face import DomainFaceRef
from neurde.solver.lbm.boundaries.parameter_resolvers import (
    require_integer_lattice,
)
from neurde.solver.lbm.boundaries.registry import register_lbm_boundary
from neurde.solver.lbm.forcing.population_source import held_back_populations
from neurde.utils.layout import SPATIAL_AXIS_NAMES
from neurde.utils.newton.warm_start import BULK

if TYPE_CHECKING:
    from neurde.context.numeric import Numeric
    from neurde.lattice.lattice import Lattice
    from neurde.solver.lbm.solver import LBMSolver
    from neurde.solver.lbm.stream.fixed.standard import StandardStream


@register_lbm_boundary("inlet")
class Inlet(BaseBoundary):
    """
    Uniform inlet on selected domain faces.

    The inlet serves a physics with one population and a physics with mass and energy
    populations. The face prescribes the velocity normal to the face, the mass
    observable of the physics and, when the run has a temperature field, the
    temperature. A runtime-control track can drive each value.

    Args:
        N_spatial_dims: Number of spatial axes.
        dimensions: Axis index of each face. A negative index counts from the last axis.
        boundaries: Side of each face, parallel to ``dimensions``. 0 is low and 1 is
            high.
        numeric: The run's precision and device.
        mass_mode: ``fixed`` prescribes the mass observable and resets the face to
            equilibrium. ``free`` takes the mass from the first interior node and
            rebuilds the unknown channels. Default ``fixed``.

    Attributes:
        mass: The mass observable of the physics (``density`` or ``height``). It is
            ``None`` until the solver is known.
        driven_params: The face quantities that a runtime-control track can drive.

    Raises:
        ValueError: If an entry of ``boundaries`` is not 0 or 1.
    """

    holds_in_a_medium: ClassVar[bool] = True

    DISPLAY: ClassVar[BoundaryDisplayStyle] = BoundaryDisplayStyle(
        key="inlet",
        label="inlet",
        color="#E45756",
    )
    open_state: ClassVar[bool] = True

    def __init__(
        self,
        N_spatial_dims: int,
        dimensions: Sequence[int],
        boundaries: Sequence[int],
        numeric: Numeric,
        mass_mode: Literal["fixed", "free"] = "fixed",
    ) -> None:
        super().__init__(N_spatial_dims, dimensions, boundaries, numeric)
        for bnd in boundaries:
            if bnd not in (0, 1):
                raise ValueError(f"boundaries entries must be 0 or 1; got {bnd!r}")
        self.mass_mode = mass_mode
        self._lattice: Lattice | None = None
        self._authored: tuple[float | None, float, float | None] | None = None
        # The physics' mass observable (``density``, ``height``), once the solver
        # is known.
        self.mass: str | None = None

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

    driven_params: ClassVar[frozenset[str]] = frozenset({"velocity", "temperature"})
    """
    Face quantities that a track can drive on an inlet.

    They are ``velocity`` and ``temperature``. :meth:`set_driven` also takes the mass
    observable of the physics. It refuses the mass observable of another physics.
    """

    def refresh_from_solver(self, solver: LBMSolver) -> None:
        """
        Read the physics' mass observable and, for free mass, the velocity set.

        The method reads the lattice through ``require_integer_lattice``, which raises
        ``RuntimeError`` for a solver without a velocity set.

        Args:
            solver: The live solver.
        """
        self.mass = solver.physics.populations.mass_observable
        if self.mass_mode == "free":
            self._lattice = require_integer_lattice(solver, context="Inlet")

    @override
    def set_driven(self, axis: str, side: str, param: str, value: float) -> None:
        """
        Drive one face parameter, and refuse a mass that the inlet cannot take.

        The inlet takes the mass observable of its physics, unless ``mass_mode`` is
        ``free``. It refuses the mass observable of another physics. Any other parameter
        follows :meth:`BaseBoundary.set_driven`, which raises ``ValueError`` for a
        quantity outside ``driven_params``.

        Args:
            axis: Name of the face's axis (``x``, ``y`` or ``z``).
            side: Side of the face, ``"low"`` or ``"high"``.
            param: Flat name of the quantity, such as ``velocity.x``.
            value: The new value, in the solver's frame.

        Raises:
            ValueError: If ``param`` is the mass observable and ``mass_mode`` is
                ``free``, or if ``param`` is the mass observable of another physics.
        """
        base = param.split(".", 1)[0]
        if self.mass is not None and base == self.mass and self.mass_mode == "free":
            raise ValueError(
                f"a free-mass inlet takes its {base!r} from the interior; there is "
                "none to drive"
            )
        if self.mass is not None and base == self.mass:
            self._driven.setdefault((axis, side), {})[param] = value
            return
        if self.mass is not None and base in mass_observable_names():
            raise ValueError(
                f"an inlet of a physics whose mass is {self.mass!r} cannot be driven "
                f"on {base!r}"
            )
        super().set_driven(axis, side, param, value)

    def __call__(self, solver: LBMSolver, fields: Fields) -> Fields:
        """Prescribe the observables on each owned face and rebuild its populations."""
        dists = fields.dists
        observables = fields.observables
        populations = solver.physics.populations
        mass = populations.mass_observable
        mass_label = populations.mass_label
        energy_label = populations.energy_label
        # In the case's units: `_face_observable` converts to the solver's.
        if self._authored is None:
            # What the case authors does not change in a run, and reading it off the
            # device is a sync.
            parameters = solver.context.physics_parameters.case
            from neurde.physics_schemes.base.freestream import freestream_speed

            try:
                v0: float | None = freestream_speed(solver.physics)
            except KeyError:
                v0 = None  # a track may still drive every face's normal velocity
            reference = parameters.tensor_by_name(mass)
            temperature = parameters.reference_temperature
            if reference is None:
                raise ValueError(
                    f"an inlet prescribes the reference {mass}, which "
                    f"{type(solver.physics).__name__} does not state"
                )
            self._authored = (
                v0,
                float(reference),
                None if temperature is None else float(temperature),
            )
        v0, mass0, t0 = self._authored

        owned_faces = list(self.iter_owned_face_refs(solver))
        if not owned_faces:
            return fields

        # What the planes are made of: the equilibrium on them is the same until one of
        # these changes, and a track drives them from the host.
        prescribed: list[float] = []

        def _face_observable(
            face: FaceSpec, name: str, authored: float
        ) -> torch.Tensor:
            """This face's value for *name*, driven or authored, in solver units."""
            value = self.driven_face_value(face, name, authored)
            prescribed.append(value)
            return solver.scalar_to(name, value)

        for ref in owned_faces:
            dim_idx = ref.dim_idx
            bnd = ref.face.boundary_index
            vel_comp = ref.face.axis
            face = ref.face

            moved_velocity = torch.movedim(observables["velocity"], dim_idx, 0)
            face_idx = face_index(bnd, moved_velocity.shape[0])
            new_velocity_face = torch.zeros_like(moved_velocity[face_idx])
            # The inlet's authored velocity is normal to the face; a track may
            # drive any component, so each one is asked for separately.
            for comp in range(new_velocity_face.shape[1]):
                authored = v0 if comp == vel_comp else 0.0
                driven = self.driven_face_value(
                    face, f"velocity.{SPATIAL_AXIS_NAMES[comp]}", authored
                )
                if driven is None:
                    raise ValueError(
                        "an inlet prescribes the freestream speed, which the "
                        f"parameters of {type(solver.physics).__name__} do not "
                        "state: set parameters.reference.velocity (or the Mach "
                        "number, where the physics closes a freestream), or drive "
                        "the face's velocity with a runtime-control track"
                    )
                prescribed.append(driven)
                new_velocity_face[:, comp] = solver.scalar_to("velocity", driven)
            # The face states a superficial velocity, and the cells hold the pore one.
            porosity = face_porosity(solver, dim_idx, bnd)
            porous = solver.porous
            if porosity is not None:
                assert porous is not None
                moved_mass = torch.movedim(observables[mass], dim_idx, 0)
                _, new_velocity_face = porous.pore_variables(
                    moved_mass[interior_index(bnd, moved_mass.shape[0])],
                    new_velocity_face,
                    porosity,
                )
            observables["velocity"] = replace_movedim_face(
                observables["velocity"], dim_idx, bnd, new_velocity_face
            )

            # An isothermal physics' temperature is one constant per sample, not a
            # field: there is no face of it to prescribe.
            temp = observables.get("temperature")
            if (
                isinstance(temp, torch.Tensor)
                and temp.shape[2:] == observables[mass].shape[2:]
            ):
                if t0 is None:
                    raise ValueError(
                        "an inlet on a run with a temperature field prescribes the "
                        f"reference temperature, which {type(solver.physics).__name__} "
                        "does not have"
                    )
                observables["temperature"] = fill_movedim_face(
                    temp, dim_idx, bnd, _face_observable(face, "temperature", t0)
                )

            if self.mass_mode == "free":
                moved_mass = torch.movedim(observables[mass], dim_idx, 0)
                observables[mass] = replace_movedim_face(
                    observables[mass],
                    dim_idx,
                    bnd,
                    moved_mass[interior_index(bnd, moved_mass.shape[0])],
                )
            elif porosity is None:
                observables[mass] = fill_movedim_face(
                    observables[mass], dim_idx, bnd, _face_observable(face, mass, mass0)
                )
            else:
                assert porous is not None
                stated = _face_observable(face, mass, mass0)
                bulk_mass, _ = porous.pore_variables(
                    stated, torch.zeros_like(new_velocity_face[:, :1]), porosity
                )
                observables[mass] = replace_movedim_face(
                    observables[mass],
                    dim_idx,
                    bnd,
                    bulk_mass.expand_as(
                        torch.movedim(observables[mass], dim_idx, 0)[
                            face_index(bnd, observables[mass].shape[dim_idx])
                        ]
                    ),
                )

        if self.mass_mode == "free":
            return self._extrapolate_unknowns(solver, fields, owned_faces)

        spatial_shape = tuple(dists[mass_label].shape[2:])
        # What the planes carry before the equilibrium there is asked for.
        prescribed_names = (mass, "velocity", "temperature")
        feqs = solve_planes(
            solver,
            mass_label,
            observables,
            owned_faces,
            spatial_shape=spatial_shape,
            windowed=False,
            like=fields,
            region="inlet",
            given=prescribed_names,
            key=("inlet", *prescribed),
            context="Inlet",
        )
        dists[mass_label] = replace_faces_from_equilibria(
            dists[mass_label],
            feqs,
            owned_faces,
            held_back=held_back_populations(solver, fields, mass_label),
        )

        if energy_label is not None:
            # The inlet keeps its own multipliers, seeded from the interior's the
            # first time they are solved: a face that has never converged has nothing
            # of its own to start from, and the cells behind it do. Each face is seen
            # alone by a closure that reads neighbours.
            geqs = solve_planes(
                solver,
                energy_label,
                observables,
                owned_faces,
                spatial_shape=spatial_shape,
                windowed=True,
                like=None,
                region="inlet",
                seed=BULK,
                given=prescribed_names,
                key=("inlet", *prescribed),
                context="Inlet",
            )
            dists[energy_label] = replace_faces_from_equilibria(
                dists[energy_label], geqs, owned_faces
            )

        return fields

    def _extrapolate_unknowns(
        self, solver: LBMSolver, fields: Fields, owned_faces: list[DomainFaceRef]
    ) -> Fields:
        """Rebuild each face's unknown channels by non-equilibrium extrapolation."""
        lattice = self._lattice
        assert lattice is not None  # refresh_from_solver ran
        dists, observables = fields.dists, fields.observables
        populations = solver.physics.populations
        spatial_shape = tuple(dists[populations.mass_label].shape[2:])
        labels = [populations.mass_label]
        if (energy := populations.energy_label) is not None:
            labels.append(energy)
        for ref in owned_faces:
            unknown = lattice.inflow_channels(
                ref.face.axis, outward_normal_sign(ref.face.boundary_index)
            )
            for label in labels:
                [eq] = solve_planes(
                    solver,
                    label,
                    observables,
                    [ref],
                    spatial_shape=spatial_shape,
                    slab=True,
                    windowed=True,
                    like=fields if label == populations.mass_label else None,
                    region="inlet_free" if label == populations.mass_label else None,
                    context="Inlet",
                )
                new, _ = extrapolate_unknown_channels(
                    dists[label],
                    eq,
                    dim_idx=ref.dim_idx,
                    bnd=ref.face.boundary_index,
                    unknown=unknown,
                )
                dists[label] = replace_movedim_face(
                    dists[label], ref.dim_idx, ref.face.boundary_index, new
                )
        return fields

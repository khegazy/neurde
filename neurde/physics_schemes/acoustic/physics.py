# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The registered ``Acoustic`` physics, a linearized LBM with source terms.

The file defines ``Acoustic``, which implements the method of [@Xiao2025]. The physics
has one density population ``F``. It owns the observables and the
reference state, and it applies the interface and gradient laws of a layered medium.

Continuum multipoles are authored as a ``multipole_sources`` ``forcing_term`` in the case
YAML. They are applied through :class:`~neurde.forcing.laws.multipole.MultipoleSourcesLaw`
and the LBM Guo path in :mod:`neurde.solver.lbm.forcing.multipole`.

Each physics keeps its class in its own ``physics.py``.
``neurde.physics_schemes.plugins`` imports this file so that ``@register_physics`` runs.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, ClassVar, Final, override

import torch
from torch import Tensor

from neurde.fields import Fields
from neurde.fields.variables.spec import VariableSpec, mesoscopic, observable
from neurde.physics_schemes.acoustic.interface import InterfaceScatter
from neurde.physics_schemes.acoustic.medium import MediumGrid, medium_link_frame
from neurde.physics_schemes.acoustic.parameters import AcousticPhysicsParameters
from neurde.physics_schemes.acoustic.transfer import SmoothTransfer
from neurde.physics_schemes.base.moment_source import MomentSource
from neurde.physics_schemes.base.pressure import PressureConvention
from neurde.physics_schemes.common.moments import density_moment
from neurde.physics_schemes.common.multipole import (
    MultipoleSourceTarget,
    multipole_source,
    multipole_variables,
)
from neurde.physics_schemes.common.viscous import ViscousPhysics
from neurde.physics_schemes.registry import register_physics
from neurde.units.dimension import LENGTH, MOMENTUM_DENSITY, UnitDimension
from neurde.units.system import UnitSystem
from neurde.units.validation import CheckResult, check_peak_velocity

if TYPE_CHECKING:
    from collections.abc import Mapping

    from neurde.context.context import NeurdeContext
    from neurde.grid import SpatialGrid
    from neurde.grid.link_frame import LinkFrame
    from neurde.units.conversion import ConversionFactors


@register_physics("acoustic")
class Acoustic(
    ViscousPhysics[AcousticPhysicsParameters],
    MultipoleSourceTarget[AcousticPhysicsParameters],
):
    """
    The LBM physics of linearized acoustics with source terms.

    The constructor is the one of
    :class:`~neurde.physics_schemes.base.physics.BasePhysics`.
    """

    density_moment = density_moment

    PhysicsParameters: Final = AcousticPhysicsParameters

    smooth_transfer: SmoothTransfer | None = None
    """
    What the populations of a smoothly varying medium are multiplied by on their way.

    The value is ``None`` where the medium is uniform within its regions.
    """

    interface_scatter: InterfaceScatter | None = None
    """What the populations that cross an interface turn into, or ``None`` for a uniform
    medium."""

    medium: MediumGrid | None = None
    """The layers on the grid of this rank, set by the grid pass, or ``None`` for a
    uniform medium."""

    # density = Sum_q F_q + q/2 — the monopole source is an additive correction
    # of the same dimension, so F still carries the density dimension.
    pressure_convention: ClassVar[PressureConvention] = PressureConvention.FLUCTUATION

    absent_pressure_reference_hint: ClassVar[str] = (
        "The recorded pressure is the acoustic pressure p'; set parameters.p_ref to "
        "record it about an ambient level."
    )

    # -------------------------------------------------------------------------------- #
    #                                   DECLARATIONS                                   #
    # -------------------------------------------------------------------------------- #

    @classmethod
    @override
    def variables(cls, D: int) -> tuple[VariableSpec, ...]:
        """Declare the acoustic population, its observables and the Guo source."""
        owner = cls.__name__
        return (
            observable("density", D, owner=owner),
            observable(
                "momentum_density",
                D,
                owner=owner,
                vector=True,
                dimension=MOMENTUM_DENSITY,
            ),
            observable("velocity", D, owner=owner, vector=True),
            observable("pressure", D, owner=owner),
            observable("temperature", D, owner=owner),
            *multipole_variables(D, owner),
            mesoscopic("time_scale", owner=owner),
        )

    @classmethod
    @override
    def unit_dimensions(cls, D: int) -> dict[str, UnitDimension | None]:
        """Add the interface position."""
        return {
            **super().unit_dimensions(D),
            "interface_position": LENGTH,
        }

    @classmethod
    @override
    def link_frame(cls, context: NeurdeContext) -> LinkFrame:
        """Compute ``n(x) = c(x) / c_s`` of the authored medium on this rank's grid."""
        parameters = context.solver_physics_parameters()
        assert isinstance(parameters, AcousticPhysicsParameters)
        return medium_link_frame(parameters, context)

    # -------------------------------------------------------------------------------- #
    #                                     BINDING                                      #
    # -------------------------------------------------------------------------------- #

    @override
    def update_spatial_variables(self, grid: SpatialGrid) -> None:
        """
        Lay the medium on the grid, then settle the relaxation time cell by cell.

        A cell streams its population ``n`` links at a time (``LinkFrame``). Where the
        medium changes, the populations that cross are scattered (``bind_stream``,
        ``after_stream``). Within a layer, the stream interpolates a fractional ``n`` for
        each cell (``StandardStream.link_pulls``). The method refuses a shifted lattice,
        because its links are no longer ``n`` times the links of the lattice, and the
        solver does not apply that case.

        Args:
            grid: The global grid of the run.

        Raises:
            NotImplementedError: If the medium is not uniform and the lattice is shifted.
        """
        self.medium = MediumGrid.rasterize(self.solver_parameters, self.context)
        medium = self.medium
        if medium is not None:
            if self.lattice.is_shifted:
                raise NotImplementedError(
                    "acoustic medium: the links of a shifted lattice are not n times "
                    "the lattice's; a medium on one is not supported."
                )
        super().update_spatial_variables(grid)

    def derived_reference_offsets(
        self, units: UnitSystem, conversion: ConversionFactors
    ) -> dict[str, tuple[float, str]]:
        """
        Derive the ambient pressure of the case, as the context's table holds it.

        The method also stores the pressure in ``self.pressure_reference``.

        Args:
            units: The unit system of the case.
            conversion: The conversion factors of the run.

        Returns:
            ``{"pressure": (p_ref, "config")}``, or an empty dict if the case states none.
        """
        offsets = self.physics_parameters.reference_offsets(
            units=units, conversion=conversion
        )
        self.pressure_reference = offsets.get("pressure")
        return {name: (value, "config") for name, value in offsets.items()}

    # -------------------------------------------------------------------------------- #
    #                       STATE: CLOSURE AND EQUATION OF STATE                       #
    # -------------------------------------------------------------------------------- #

    @override
    def get_observables(self, moments: Mapping[str, Tensor]) -> dict[str, Tensor]:
        """
        Close the acoustic state: ``u = j / rho`` and the pressure [@Xiao2025, Eq. 22].

        Args:
            moments: The declared moments ``density`` and ``momentum_density``.

        Returns:
            The ``density``, ``momentum_density``, ``pressure``, ``velocity`` and
            ``temperature``. The temperature is the reference temperature of the lattice.
        """
        density, momentum = moments["density"], moments["momentum_density"]
        observables = {
            "density": density,
            "momentum_density": momentum,
            "velocity": momentum / self.numeric.clamp_floor(density),
            "temperature": torch.full_like(density, self.lattice.reference_temperature),
        }
        observables["pressure"] = self.get_pressure(observables)
        return observables

    @override
    def moments(self, populations: Mapping[str, Tensor]) -> dict[str, Tensor]:
        """Compute the declared moments, with the momentum on the links of each cell."""
        moments = super().moments(populations)
        moments["momentum_density"] = self.context.grid.link_frame.on_physical_links(
            moments["momentum_density"]
        )
        return moments

    @override
    def get_pressure(self, observables: Mapping[str, Tensor]) -> Tensor:
        """
        Compute the acoustic pressure ``p' = c0^2 (rho - rho0)``.

        The pressure is the fluctuation about the rest state. This is [@Xiao2025, Eq. 22]. ``c0`` is the lattice sound speed that the populations
        propagate at. In a layered medium, ``rho0`` and ``c0`` are the values of each cell.
        When sources are active, the density must be the corrected density of
        [@Xiao2025, Eq. 17].

        Args:
            observables: The observables of the state, with ``density``.

        Returns:
            The pressure fluctuation.
        """
        rho0 = self.physics_parameters.reference.density
        sound_speed_squared = self.physics_parameters.fluid_sound_speed**2
        if self.medium is not None:
            rho0 = self.medium.density
            sound_speed_squared = sound_speed_squared * self.medium.links.scale**2
        return sound_speed_squared * (observables["density"] - rho0)

    # -------------------------------------------------------------------------------- #
    #                                    RELAXATION                                    #
    # -------------------------------------------------------------------------------- #

    @override
    def relaxation_viscosity(self) -> Tensor:
        """Compute ``nu / c^2`` from the viscosity and the link length of each node."""
        if self.medium is None:
            return super().relaxation_viscosity()
        return self.medium.kinematic_viscosity / self.medium.links.scale**2

    # -------------------------------------------------------------------------------- #
    #                                     SOURCES                                      #
    # -------------------------------------------------------------------------------- #

    @override
    def moment_source(self, fields: Fields, moments: dict[str, Tensor]) -> MomentSource:
        """Return the body force (Guo) and the multipole sources."""
        del moments
        force = fields.forcing.get("momentum_source")
        return MomentSource(force=force) + multipole_source(fields)

    # -------------------------------------------------------------------------------- #
    #                                CHECKS AND REPORTS                                #
    # -------------------------------------------------------------------------------- #

    @override
    def rollout_checks(self, fields: Fields) -> list[CheckResult]:
        """
        Check the flow speed against the sound speed.

        The physics is linearized about rest. A strong or slow source can drive a jet of
        ``F / (rho omega)`` that is supersonic. See
        :func:`~neurde.units.validation.check_peak_velocity`. A surrogate that does not
        predict the velocity has nothing to check.

        Args:
            fields: The state after an accepted step.

        Returns:
            The checks of the base class, then the peak-velocity check. The method returns
            only the base checks if ``fields`` has no velocity.
        """
        checks = super().rollout_checks(fields)
        velocity = fields.observables.get("velocity")
        if velocity is None:
            return checks
        speed = self.context.grid.link_frame.in_unit_links(
            torch.linalg.vector_norm(velocity, dim=1, keepdim=True)
        )
        peak = speed.amax().item()
        return [
            *checks,
            check_peak_velocity(
                peak,
                self.lattice.reference_sound_speed,
                self.context.units.system.tolerances.compressibility,
            ),
        ]

# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The runtime parameters of the acoustic physics and their reference state.

The case holds the compose-time :class:`AcousticParameters`, which are the YAML
``physics.parameters`` as floats. The run holds :class:`AcousticPhysicsParameters` on
``NeurdeContext.physics_parameters``.

Each physics keeps its runtime parameters in its own ``parameters.py``, on the shared
bases of ``neurde.physics_schemes.base.physics_parameters``. ``Acoustic`` physics and the
medium code import this file, and ``from_case_parameters`` builds the tensors here.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any, ClassVar, Literal, override

import torch
from torch import Tensor

from neurde.config.physics.acoustic import AcousticFieldMedium, AcousticParameters
from neurde.config.physics.base import (
    require_physics_dimension,
)
from neurde.physics_schemes.base.physics_parameters import (
    ReferenceState,
    ViscousPhysicsParameters,
)
from neurde.utils.dict_utils import NOTHING

if TYPE_CHECKING:
    from collections.abc import Mapping

    from neurde.context.numeric import Numeric
    from neurde.units.conversion import ConversionFactors
    from neurde.units.system import UnitSystem


@dataclass(frozen=True, slots=True)
class AcousticReferenceState(ReferenceState):
    """
    The runtime reference state of a linearized acoustic run.

    Args:
        density: The linearization density ρ₀, in the case's units.
    """

    density: Tensor


@dataclass(frozen=True, slots=True)
class AcousticPhysicsParameters(ViscousPhysicsParameters[AcousticParameters]):
    """
    The runtime acoustic physics parameters, for the collision and the sources.

    A layered medium states one value of each quantity for each of ``L`` layers. A field
    medium states the recipe of the files that hold the medium.

    Args:
        reference: The reference state. It holds the reference density ρ₀.
        temperature: The lattice variance θ₀, in the case's units.
        kinematic_viscosity: The kinematic viscosity ν, in lattice units after the
            normalization. ``None`` for a field medium, which relaxes with its
            ``field_time_scale``.
        p_ref: The ambient pressure in the case's units. ``None`` means the fluctuation
            alone.
        medium_axis: The axis that the layers lie along. ``None`` means a uniform medium.
        medium_dip: The angle in degrees that the interfaces make with the other axis
            (``AcousticMedium.dip``).
        link_scale_degree: The degree at which ``n`` is sampled between nodes
            (``AcousticMedium.link_scale_degree``).
        layer_density: The density ρ₀ of each layer, in the order that the layers lie
            along ``medium_axis``. Shape ``(L,)``.
        layer_fluid_sound_speed: The sound speed c of each layer. Shape ``(L,)``.
        layer_kinematic_viscosity: The viscosity ν of each layer. Shape ``(L,)``.
        layer_density_end: The density ρ₀ at the last interface of each layer. Shape
            ``(L,)``. It equals the own density where the layer is uniform.
        layer_fluid_sound_speed_end: The sound speed c at the last interface of each
            layer. Shape ``(L,)``. It equals the own speed where the layer is uniform.
        interfaces: The position along ``medium_axis`` of each plane between layers.
            Shape ``(L - 1,)``.
        field_sound_speed_asset: The name of the case asset that holds the sound speed
            array of a medium that is a field (``AcousticFieldMedium``). ``None`` means
            that the medium is not a field.
        field_density_asset: The name of the case asset that holds the density array of
            a medium that is a field. ``None`` when the medium is not a field.
        field_sound_speed_scale: The sound speed per unit of the sound speed numbers of
            the field. A scalar.
        field_density_scale: The density per unit of the density numbers of the field. A
            scalar.
        field_source_spacing: The data cell of the field, as a scalar in grid cells. The
            run reads it in solver units.
        field_origin: Where the grid starts in the field, in cells of the grid. Shape
            ``(D,)``.
        field_sound_speed_clip: The ``(lowest, highest)`` sound speed of the field. Shape
            ``(2,)``. ``None`` means no clip.
        field_time_scale: The ``tau`` with which every cell of a field relaxes.
    """

    reference: AcousticReferenceState
    lattice_variance: ClassVar[bool] = True
    temperature: Tensor
    kinematic_viscosity: Tensor | None = None
    p_ref: float | None = None
    medium_axis: int | None = None
    medium_dip: float = 0.0
    link_scale_degree: Literal[1, 3] = 1
    layer_density: Tensor | None = None
    layer_fluid_sound_speed: Tensor | None = None
    layer_kinematic_viscosity: Tensor | None = None
    layer_density_end: Tensor | None = None
    layer_fluid_sound_speed_end: Tensor | None = None
    interfaces: Tensor | None = None
    field_sound_speed_asset: str | None = None
    field_density_asset: str | None = None
    field_sound_speed_scale: Tensor | None = None
    field_density_scale: Tensor | None = None
    field_source_spacing: Tensor | None = None
    field_origin: Tensor | None = None
    field_sound_speed_clip: Tensor | None = None
    field_time_scale: float | None = None

    @property
    def reference_temperature(self) -> Tensor:
        """The lattice temperature, which the physics states itself."""
        return self.temperature

    @property
    def fluid_sound_speed(self) -> Tensor:
        """The speed the populations propagate at, ``sqrt(θ₀)``."""
        return torch.sqrt(self.temperature)

    @override
    def default_convection_velocity(self, *, lattice_temperature: float) -> float:
        """
        Return the speed that the populations propagate at, as the fallback.

        Args:
            lattice_temperature: The temperature of the lattice. The method does not read
                it.

        Returns:
            The speed, in the units of the case.
        """
        del lattice_temperature
        return float(self.fluid_sound_speed)

    @override
    def reference_offsets(
        self,
        *,
        units: UnitSystem,
        initial_conditions: Mapping[str, Any] = NOTHING,
        conversion: ConversionFactors | None = None,
    ) -> dict[str, float]:
        """
        Return the ambient pressure that the case states.

        The fluctuation is measured from this pressure.

        A lattice run has no offset, because its pressure is already the fluctuation. A
        physical run has an offset only when the case states ``p_ref``. The acoustic
        equation fixes the fluctuation and nothing else, so there is no ambient to derive.

        Args:
            units: The unit system of the case.
            initial_conditions: The initial conditions of the case. The method ignores
                them.
            conversion: The conversion factors of the run. The method ignores them.

        Returns:
            ``{"pressure": p_ref}``, or an empty dict.
        """
        del initial_conditions, conversion
        if units.name in (None, "lattice") or self.p_ref is None:
            return {}
        return {"pressure": self.p_ref}

    @override
    def _scale_name(self, name: str) -> str:
        """The layer values convert as the quantity they hold."""
        return {
            "layer_density": "density",
            "layer_fluid_sound_speed": "velocity",
            "layer_kinematic_viscosity": "kinematic_viscosity",
            "layer_density_end": "density",
            "layer_fluid_sound_speed_end": "velocity",
            "interfaces": "interface_position",
            "field_sound_speed_scale": "velocity",
            "field_density_scale": "density",
            "field_source_spacing": "interface_position",
            "field_origin": "interface_position",
            "field_sound_speed_clip": "velocity",
        }.get(name, name)

    @classmethod
    def from_case_parameters(
        cls,
        parameters: AcousticParameters,
        *,
        numeric: Numeric,
        reference_temperature: float | None = None,
        temperature_scale: float = 1.0,
        units: UnitSystem | None = None,
    ) -> AcousticPhysicsParameters:
        """
        Build the acoustic parameters of the run from the compose-closed case block.

        The method overrides ``BasePhysicsParameters.from_case_parameters``. It reads the
        layers or the field recipe of the medium and checks them against the dimension.

        Args:
            parameters: The compose-closed acoustic parameters of the case.
            numeric: The numeric of the run. It makes the tensors.
            reference_temperature: The θ₀ of the lattice. It is required.
            temperature_scale: The temperature unit of the run. The temperature is
                ``reference_temperature * temperature_scale``.
            units: The unit system. The method ignores it.

        Returns:
            The acoustic parameters of the run.

        Raises:
            ValueError: If ``reference_temperature`` is ``None``. The same error follows
                if the ``origin`` of a field medium has a length other than the dimension,
                if ``medium.axis`` is not an axis of the run, or if ``medium.dip`` is not
                zero in a run that is not two-dimensional.
        """
        del units
        if reference_temperature is None:
            raise ValueError(
                "AcousticPhysicsParameters requires reference_temperature."
            )
        dimension = require_physics_dimension(parameters)
        medium = parameters.medium
        uniform = cls(
            reference=AcousticReferenceState(
                density=numeric.tensor(parameters.reference.density)
            ),
            temperature=numeric.tensor(reference_temperature * temperature_scale),
            kinematic_viscosity=(
                None
                if parameters.kinematic_viscosity is None
                else numeric.tensor(parameters.kinematic_viscosity)
            ),
            p_ref=parameters.p_ref,
        )
        if isinstance(medium, AcousticFieldMedium):
            origin = medium.origin or [0.0] * dimension
            if len(origin) != dimension:
                raise ValueError(
                    f"medium.origin has {len(origin)} lengths, the run {dimension} axes"
                )
            return replace(
                uniform,
                link_scale_degree=medium.link_scale_degree,
                field_sound_speed_asset=medium.sound_speed.asset,
                field_density_asset=medium.density.asset,
                field_sound_speed_scale=numeric.tensor(medium.sound_speed.scale),
                field_density_scale=numeric.tensor(medium.density.scale),
                field_source_spacing=numeric.tensor(medium.source_spacing),
                field_origin=numeric.tensor(origin),
                field_sound_speed_clip=(
                    None
                    if medium.clip_sound_speed is None
                    else numeric.tensor(list(medium.clip_sound_speed))
                ),
                field_time_scale=medium.time_scale,
            )
        ambient = parameters.kinematic_viscosity
        assert ambient is not None
        if medium is not None and medium.axis >= dimension:
            raise ValueError(
                f"medium.axis {medium.axis} is not an axis of a {dimension}-D run"
            )
        if medium is not None and medium.dip != 0.0 and dimension != 2:
            raise ValueError(
                f"medium.dip tilts the layers in a 2-D run, not {dimension}-D"
            )
        layers = (
            None
            if medium is None
            else torch.stack(
                [
                    numeric.tensor(
                        layer.over(
                            density=parameters.reference.density,
                            kinematic_viscosity=ambient,
                        )
                    )
                    for layer in medium.layers
                ]
            )
        )
        return replace(
            uniform,
            medium_axis=None if medium is None else medium.axis,
            medium_dip=0.0 if medium is None else medium.dip,
            link_scale_degree=1 if medium is None else medium.link_scale_degree,
            layer_density=None if layers is None else layers[:, 0],
            layer_fluid_sound_speed=None if layers is None else layers[:, 1],
            layer_kinematic_viscosity=None if layers is None else layers[:, 2],
            layer_density_end=None if layers is None else layers[:, 3],
            layer_fluid_sound_speed_end=None if layers is None else layers[:, 4],
            interfaces=None if medium is None else numeric.tensor(medium.interfaces),
        )

    def resolve_kinematic_viscosity(self, length: Tensor) -> Tensor:
        """
        Resolve the authored viscosity in the units of the solver.

        The viscosity does not depend on the grid. For a field medium it is the viscosity
        at ``n = 1``, which is ``(tau - 1/2) theta_0``.

        Args:
            length: The length of the Reynolds number. The method ignores it.

        Returns:
            The kinematic viscosity.
        """
        del length
        if self.kinematic_viscosity is not None:
            return self.kinematic_viscosity
        assert self.field_time_scale is not None
        return (self.field_time_scale - 0.5) * self.temperature

# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Define the ``acoustic`` physics config: reference state, medium and parameters.

Each physics has its own file so that it registers its config in ``PHYSICS_CONFIGS`` and
:mod:`neurde.physics_schemes.acoustic` reads its parameters without the other physics.

The block is what a case states for the linearized acoustics, validated.
"""

from __future__ import annotations

from itertools import pairwise
from typing import TYPE_CHECKING, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from neurde.config.physics.base import (
    PHYSICS_CONFIGS,
    BaseParameters,
    BaseReferenceSpec,
    PhysicsBlockConfig,
    reject_fluid_gas_constant_inputs,
)

if TYPE_CHECKING:
    pass


class AcousticReferenceSpec(BaseReferenceSpec):
    """
    The compose-time rest state for linearized acoustics.

    The block has no sound speed. The populations propagate at the lattice's speed, so
    the sound speed is the lattice's. It is ``fluid_sound_speed`` on the runtime
    parameters. The layers of a medium state their own.

    ``length`` is the characteristic length of the problem in the case's units, such as
    the size of a scattering obstacle. A derived grid (``discretization.optimal``) puts
    ``points_per_reference_length`` cells across it where that is finer than the
    wavelength asks. It is not the domain, which is ``discretization.spatial.length``.
    """

    # The ambient density, in the case's units. A layer that states no density takes it.
    density: float
    # The characteristic length, in the case's units. Only a derived grid that asks
    # `points_per_reference_length` requires it.
    length: float | None = None


class AcousticLayer(BaseModel):
    """
    One layer of the medium, uniform unless it states where it ends.

    A layer always states its sound speed, which is what makes it a layer. Its density
    and viscosity are the ambient ones (``reference.density``, ``kinematic_viscosity``)
    where unset.

    A layer between two interfaces can state the sound speed or the density that it has
    at its far end. They then vary linearly across the layer, from the layer's own
    values at its first interface. The medium is smooth when the next layer starts where
    this one ends. If it does not, the jump is an interface like any other.
    """

    model_config = ConfigDict(extra="forbid")

    fluid_sound_speed: float = Field(gt=0)
    """
    The sound speed, in the case's units.

    Against the lattice's speed, it sets the link length of the layer.
    """

    # The density of the layer, in the case's units. `None` takes `reference.density`.
    density: float | None = Field(default=None, gt=0)
    kinematic_viscosity: float | None = Field(default=None, gt=0)
    """
    The viscosity that sets the attenuation of the layer.

    The relation is ``tau = 1/2 + nu / c^2`` [@Xia2022, Eq. 34a].
    """

    fluid_sound_speed_end: float | None = Field(default=None, gt=0)
    """The sound speed at the last interface of the layer, uniform when unset."""

    density_end: float | None = Field(default=None, gt=0)
    """The density at the last interface of the layer, uniform when unset."""

    @property
    def ramps(self) -> bool:
        """Whether the layer varies between its two interfaces."""
        return self.fluid_sound_speed_end is not None or self.density_end is not None

    def over(
        self, *, density: float, kinematic_viscosity: float
    ) -> tuple[float, float, float, float, float]:
        """
        Return the values of the layer, with the ambient values where it states none.

        Args:
            density: The ambient density.
            kinematic_viscosity: The ambient viscosity.

        Returns:
            A tuple of five elements. They are the density, the sound speed, the
            viscosity, the density at the far end and the sound speed at the far end. A
            layer that does not ramp has the same values at both ends.
        """
        start = density if self.density is None else self.density
        return (
            start,
            self.fluid_sound_speed,
            kinematic_viscosity
            if self.kinematic_viscosity is None
            else self.kinematic_viscosity,
            start if self.density_end is None else self.density_end,
            self.fluid_sound_speed
            if self.fluid_sound_speed_end is None
            else self.fluid_sound_speed_end,
        )


class AcousticMedium(BaseModel):
    """
    A medium made of parallel layers, in the order they lie along ``axis``.

    ``interfaces`` are the positions of the planes between consecutive layers along
    ``axis``, in the case's lengths (cells under ``units: lattice``). The nodes before
    the first belong to the first layer.

    With a ``dip`` (a 2-D run) the planes are tilted. Interface ``p`` is the line
    ``x_axis + tan(dip) x_other = p``. It meets the axis at ``p`` and makes the angle
    ``dip`` with the other axis, so ``dip = 0`` is the planes across the axis. The nodes
    on one side of a line are one layer, and an interface is a staircase of cell faces
    (`neurde.physics_schemes.acoustic.interface`).
    """

    model_config = ConfigDict(extra="forbid")

    # The index of the axis that the layers lie along, counted from 0. It is below the
    # dimension of the run.
    axis: int = Field(ge=0)
    dip: float = Field(default=0.0, gt=-90.0, lt=90.0)
    """The angle, in degrees, that the interfaces make with the other axis."""
    # The layers, in the order they lie along `axis`. At least one.
    layers: list[AcousticLayer] = Field(min_length=1)
    # The plane positions between consecutive layers, increasing, in the case's lengths.
    # One fewer than the layers, so empty for a single layer.
    interfaces: list[float] = Field(default_factory=list)
    link_scale_degree: Literal[1, 3] = 1
    """
    How ``n = c / c_s`` is sampled between nodes at the midpoint of a link.

    1 is linear and exact on a ramp. 3 is cubic Lagrange and exact on a profile up to
    cubic.
    """

    @model_validator(mode="after")
    def _interfaces_separate_the_layers(self) -> AcousticMedium:
        layers, interfaces = len(self.layers), len(self.interfaces)
        if interfaces != layers - 1:
            needed = layers - 1
            raise ValueError(
                f"{layers} {'layer needs' if layers == 1 else 'layers need'} "
                f"{needed} {'interface' if needed == 1 else 'interfaces'} between "
                f"them, got {interfaces}"
            )
        if any(upper <= lower for lower, upper in pairwise(self.interfaces)):
            raise ValueError(
                f"interfaces must increase along the axis, got {self.interfaces}"
            )
        outer = (self.layers[0], self.layers[-1])
        if len(self.layers) > 1 and any(layer.ramps for layer in outer):
            raise ValueError(
                "the first and the last layer have no second interface to end at: "
                "only a layer between two interfaces may ramp"
            )
        if len(self.layers) == 1 and self.layers[0].ramps:
            raise ValueError("a single layer has no interfaces to ramp between")
        return self


class AcousticFieldSource(BaseModel):
    """One array of the medium field: an asset and the meaning of its numbers."""

    model_config = ConfigDict(extra="forbid")

    asset: str
    """
    The name of an entry of ``case.assets``.

    The entry is a SEG-Y file or a ``.npy`` array whose axes are the grid's.
    """

    scale: float = Field(default=1.0, gt=0)
    """
    The quantity in the case's units per unit of the numbers in the file.

    For example, ``1000`` converts a sound speed published in km/s to a case in m/s.
    """


class AcousticFieldMedium(BaseModel):
    """
    A medium that varies from cell to cell, read from files.

    The files are the data as published. This block says where the grid lies in them.
    The data cell is ``source_spacing`` long, and the cell of the grid is a whole number
    of them. Each solver cell is the effective medium of the data cells it covers
    (`neurde.physics_schemes.acoustic.field`). The window starts at ``origin`` and covers
    the grid.

    The medium is smooth. It has no interface, so a jump in the data is a steep ramp
    over a cell or two.
    """

    model_config = ConfigDict(extra="forbid")

    # The file that holds the sound speed of every data cell, with its scale to the
    # case's units.
    sound_speed: AcousticFieldSource
    # The file that holds the density of every data cell. Its array has the shape of the
    # sound speed array.
    density: AcousticFieldSource

    source_spacing: float = Field(gt=0)
    """The data cell length, in the case's lengths (cells under ``units: lattice``)."""

    origin: list[float] | None = None
    """
    Where the first cell of the grid starts in the data, one length per axis.

    When unset, the window starts at the origin of the data.
    """

    time_scale: float = Field(gt=0.5)
    """
    The BGK ``tau`` of every cell.

    The relation is ``nu = c^2 (tau - 1/2)`` [@Xia2022, Eq. 34a]. The viscosity of
    each cell is therefore derived from its own sound speed, and ``nu / n^2`` is the
    same everywhere. A field states no ``kinematic_viscosity`` of its own, and neither
    does the case.
    """

    clip_sound_speed: tuple[float, float] | None = None
    """
    The ``(lowest, highest)`` sound speed, in the case's units.

    The clip applies to the data before it is averaged. The model that a case poses is
    the clipped one.
    """

    link_scale_degree: Literal[1, 3] = 1
    """
    How ``n = c / c_s`` is sampled between nodes at a link's midpoint.

    The setting is that of `AcousticMedium.link_scale_degree`.
    """

    @model_validator(mode="after")
    def _a_window_and_a_clip_are_well_formed(self) -> AcousticFieldMedium:
        if self.origin is not None and any(value < 0 for value in self.origin):
            raise ValueError(f"origin must not be negative, got {self.origin}")
        if self.clip_sound_speed is not None:
            low, high = self.clip_sound_speed
            if not 0 < low <= high:
                raise ValueError(
                    "clip_sound_speed must be 0 < lowest <= highest, got "
                    f"{self.clip_sound_speed}"
                )
        return self


class AcousticParameters(BaseParameters):
    """The case parameters for the acoustic (linearized) physics (Hydra and compose)."""

    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    kinematic_viscosity: float | None = Field(default=None, gt=0)
    """
    The viscosity, in the case's units (the lattice's under ``units: lattice``).

    BGK relaxes by ``tau = 1/2 + nu_l / theta_0``, with ``nu_l`` the value in the units
    of the solver. There is no Reynolds closure, because a linearized acoustic problem
    has no flow speed to scale it by. The parameter is required, except for a field
    medium. A field medium states its time scale instead
    (`AcousticFieldMedium.time_scale`) and cannot state this.
    """

    # The ambient state: the rest density and the characteristic length of the problem.
    reference: AcousticReferenceSpec

    p_ref: float | None = None
    """
    The ambient pressure that the recorded pressure refers to.

    It is in the case's units. Linear acoustics fixes only the fluctuation
    ``p' = c^2 (rho - rho0)``. The ambient is therefore a fact about the problem (the
    atmosphere, the depth) that a case states. A physical run adds it back on output and
    subtracts it from a pressure it is given. When unset, the run records the
    fluctuation alone. A lattice run has none.
    """

    medium: AcousticMedium | AcousticFieldMedium | None = None
    """
    The medium of the problem.

    It is parallel layers of different density, sound speed and viscosity, or a field
    read from files. When unset, the medium is uniform at the sound speed of the
    lattice.
    """

    @model_validator(mode="before")
    @classmethod
    def _no_fluid_gas_constant(cls, data: object) -> object:
        return reject_fluid_gas_constant_inputs(data, "acoustic", cls)

    @model_validator(mode="after")
    def _a_field_states_tau_and_every_other_medium_a_viscosity(
        self,
    ) -> AcousticParameters:
        field = isinstance(self.medium, AcousticFieldMedium)
        if field and self.kinematic_viscosity is not None:
            raise ValueError(
                "a field medium relaxes every cell with its time_scale and "
                "derives each cell's viscosity from it: kinematic_viscosity must be "
                "unset"
            )
        if not field and self.kinematic_viscosity is None:
            raise ValueError("kinematic_viscosity is required")
        return self


@PHYSICS_CONFIGS.register
class AcousticPhysicsConfig(PhysicsBlockConfig):
    """The ``physics:`` block of the ``acoustic`` physics."""

    # The tag that selects this physics in the `physics:` union.
    type: Literal["acoustic"] = "acoustic"
    # The authored parameters. A run needs them, because completing the parameters
    # refuses `None`.
    parameters: AcousticParameters | None = None

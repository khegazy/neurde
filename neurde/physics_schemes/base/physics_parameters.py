# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The runtime physics parameters of a run, as tensors, and their shared bases.

Each physics defines the case ``*Parameters`` (Pydantic, read from YAML) and the
``*PhysicsParameters`` (a frozen dataclass of tensors) in ``<physics>/parameters.py``.
This file holds the shared runtime bases, the conversion between the case's units and the
lattice units, and :class:`PhysicsParametersView`. Equilibria and stabilizer read the
parameters through that live view.

It is separate from ``BasePhysics`` because the context, the units and every physics
package import the parameter bases, and ``BasePhysics`` imports them in turn.
"""

from __future__ import annotations

import abc
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, fields, replace
from typing import TYPE_CHECKING, Any, ClassVar, Generic, Self, overload, override

import torch
from pydantic import BaseModel
from torch import Tensor
from typing_extensions import TypeVar

from neurde.units.framed import Framed
from neurde.units.similarity import SimilarityParameters
from neurde.utils.dict_utils import NOTHING

if TYPE_CHECKING:
    from neurde.context.context import NeurdeContext
    from neurde.context.numeric import Numeric
    from neurde.units.conversion import ConversionFactors
    from neurde.units.system import UnitSystem
    from neurde.units.table import Units

CaseT = TypeVar("CaseT", bound=BaseModel, default=Any)
"""
The authored ``*Parameters`` model that a ``*PhysicsParameters`` is built from.

It defaults to ``Any``, so that "some physics parameters" needs no argument.
"""


@overload
def _convert(value: Tensor | str, name: str, table: Units) -> Tensor | str: ...
@overload
def _convert(
    value: Tensor | str | None, name: str, table: Units
) -> Tensor | str | None: ...
def _convert(
    value: Tensor | str | None, name: str, table: Units
) -> Tensor | str | None:
    """Convert one stated field to lattice units."""
    if not isinstance(value, Tensor):
        return value
    entry = table.get(name)
    if entry is None or entry.factor is None or entry.factor == 1.0:
        return value
    return value / entry.factor


@dataclass(frozen=True, slots=True, kw_only=True)
class ReferenceState:
    """
    The runtime reference observable state of a physics.

    A subclass declares the reference keys, such as density and temperature. The
    ``from_case_parameters`` of each physics copies the leaves that the case states under
    ``parameters.reference``. A leaf that the case does not state stays ``None``.

    Args:
        density: The reference mass density, for a physics that has one. Shallow water
            has a height instead.
        temperature: The reference temperature, for a physics whose thermodynamics are
            not pinned.
        length: The length that a dimensionless number refers to, in the case's units.
            The conversion does not scale it with the other leaves. If it is unset, the
            number refers to the first length of the domain.
    """

    density: Tensor | None = None
    temperature: Tensor | None = None
    length: Tensor | None = None

    def as_mapping(self) -> dict[str, Tensor]:
        """
        Project the stated leaves to a read-only mapping, for name resolution only.

        See :class:`BasePhysicsParameters`.

        Returns:
            The leaves that are not ``None``, by field name.
        """
        return {
            f.name: getattr(self, f.name)
            for f in fields(self)
            if getattr(self, f.name) is not None
        }

    def scales(self) -> dict[str, float]:
        """
        Collect the reference values that are a single number, by name.

        Examples are the density, the temperature, the length and the velocity. A value
        that the case does not state is absent.

        Returns:
            The values as Python floats.
        """
        return {
            name: value.item()
            for name, value in self.as_mapping().items()
            if value.numel() == 1
        }

    def converted(self, table: Units) -> Self:
        """
        Convert this reference state to lattice units.

        It moves only with its parameters, through
        :meth:`BasePhysicsParameters.converted`. The way back is the ``case`` of the
        parameters.

        Args:
            table: The unit table that supplies the factor of each name.

        Returns:
            A converted copy.
        """
        return replace(
            self,
            **{
                f.name: _convert(getattr(self, f.name), f.name, table)
                for f in fields(self)
            },
        )


@dataclass(frozen=True, slots=True)
class BasePhysicsParameters(Framed, Generic[CaseT]):
    """
    The runtime physics parameters that every physics shares.

    The class is generic over ``CaseT``, the authored ``*Parameters`` model that the
    ``from_case_parameters`` and ``eos_temperature_scale`` of the physics read. The
    tensor leaves stay in the case's units until :meth:`converted` divides them by the
    factor of their name in the unit table. Each physics builds them with its
    ``from_case_parameters``.

    Args:
        reference: The reference observable state.
    """

    reference: ReferenceState

    lattice_variance: ClassVar[bool] = False
    """
    Whether ``temperature`` is the velocity variance θ₀ of the lattice.

    If true, ``temperature`` is a velocity squared and no thermodynamic temperature. The
    isothermal physics, the acoustic physics and shallow water are such physics. The unit
    scale of ``temperature`` is then ``C_u²`` (``eos_temperature_scale``). Hence
    ``temperature``, ``fluid_sound_speed`` and ``velocity_init`` convert like any other
    parameter.
    """

    @property
    def reference_temperature(self) -> Tensor | None:
        """The temperature the physics' reference state is expanded about, if any."""
        return self.reference.temperature

    def similarity(self) -> SimilarityParameters:
        """
        Return the similarity groups that the case states for this physics.

        Returns:
            The groups. The default is none.
        """
        return SimilarityParameters()

    def default_convection_velocity(
        self, *, lattice_temperature: float
    ) -> float | None:
        """
        Return the fallback convection speed of this physics, in the units of the case.

        The caller uses it only when ``convection_velocity`` is unset and ``velocity_init``
        is absent. The default ``None`` opts out of ``time_convection``.

        Args:
            lattice_temperature: The temperature that the reference temperature of the
                lattice stands for, in the units of the case. A physics whose sound
                speed follows the lattice reads it.

        Returns:
            The speed, or ``None``.
        """
        del lattice_temperature
        return None

    def reference_offsets(
        self,
        *,
        units: UnitSystem,
        initial_conditions: Mapping[str, Any] = NOTHING,
        conversion: ConversionFactors | None = None,
    ) -> dict[str, float]:
        """
        Return the affine offsets that this physics measures from, in the case's units.

        An offset is the reference level that a recorded quantity is a fluctuation about,
        such as the ambient pressure. The parameters answer, so that the context can settle
        the units before a physics exists. By default there is no offset.

        Args:
            units: The unit system of the case.
            initial_conditions: The initial conditions of the case. A physics can take an
                offset from the painted state.
            conversion: The conversion factors of the run. ``None`` when there are none
                yet.

        Returns:
            The offsets by variable name.
        """
        del units, initial_conditions, conversion
        return {}

    def tensor_by_name(self, name: str) -> Tensor | None:
        """
        Look up a parameter by name, as a number.

        Args:
            name: The name of the parameter.

        Returns:
            The tensor, or ``None`` if the physics has no such name.

        Raises:
            TypeError: If the name holds a string.
        """
        value = self.by_name(name)
        if isinstance(value, str):
            raise TypeError(f"parameter {name!r} is the string {value!r}, not a number")
        return value

    def by_name(self, name: str) -> Tensor | str | None:
        """
        Look up one parameter by name.

        A case names parameters in places that a field access cannot reach. Examples are a
        ``convection_velocity: fluid_sound_speed`` selector, the input channels of a
        learned equilibrium, and a runtime-control target path. Those need a lookup. It is
        stated here once and not rebuilt from ``getattr`` at each call site. Properties
        answer too, so a derived quantity can be named. The lookup falls back to the
        ``reference`` leaves, and the name ``reference`` returns ``None``.

        Args:
            name: The name of the parameter.

        Returns:
            The tensor or string, or ``None`` if the physics has no such name.
        """
        if name == "reference":
            return None
        value = getattr(self, name, None)
        if value is None:
            value = getattr(self.reference, name, None)
        return value

    def as_mapping(self) -> dict[str, Tensor | str]:
        """
        Project the parameters to a read-only mapping for lookup by name.

        The mapping is for name resolution only. Its users are the convection selector,
        the input channels of a learned equilibrium and a runtime-control target path. It
        is not a general way to read a parameter. Use the field, so that a typo is an
        ``AttributeError`` at the call site and not a ``None`` three frames away.

        Returns:
            The own parameters that are not ``None``, by name.
        """
        found = {}
        for name in self.own_names():
            value = getattr(self, name, None)
            if value is not None:
                found[name] = value
        return found

    def own_names(self) -> tuple[str, ...]:
        """
        List the own parameters of the physics: its fields and what it derives.

        The ``reference`` subsection is absent on purpose. It is its own carrier, and the
        lookups that need it take it separately. A projection that folded it in would put
        ``density`` and ``temperature`` into the parameter namespace. A component that
        enumerates parameter names would then pick them up.

        Returns:
            The field names, then the names of the properties.
        """
        derived = tuple(
            name
            for name in dir(type(self))
            if not name.startswith("_")
            and name not in vars(Framed)
            and isinstance(getattr(type(self), name, None), property)
        )
        return self.field_names() + derived

    def field_names(self) -> tuple[str, ...]:
        """
        List the stated parameters, which are the fields that a patch can write.

        Returns:
            The field names, without ``reference`` and ``converted_from``.
        """
        return tuple(
            f.name
            for f in fields(self)
            if f.name not in ("reference", "converted_from")
        )

    def converted(self, table: Units) -> Self:
        """
        Convert these parameters to lattice units.

        The conversion divides only the stated fields. The properties recompute themselves
        from the converted inputs. Call it on parameters in the case's units. The copy
        keeps them as its ``case``, which is the exact way back at every precision.

        Args:
            table: The unit table that supplies the factor of each name.

        Returns:
            A converted copy.
        """
        return self.as_converted(
            reference=self.reference.converted(table),
            **{
                name: _convert(getattr(self, name), self._scale_name(name), table)
                for name in self.field_names()
            },
        )

    def _scale_name(self, name: str) -> str:
        """Name the unit entry and the spec that convert the stated field ``name``."""
        return name

    @classmethod
    def from_case_parameters(
        cls,
        parameters: CaseT,
        *,
        numeric: Numeric,
        reference_temperature: float | None = None,
        temperature_scale: float = 1.0,
        units: UnitSystem | None = None,
    ) -> Self:
        """
        Build the parameters of the run from the compose-closed block of the case.

        The base class does not implement it. Use a concrete ``PhysicsParameters`` type.

        Args:
            parameters: The compose-closed ``*Parameters`` of the case.
            numeric: The numeric of the run. It makes the tensors.
            reference_temperature: The θ₀ of the lattice. ``None`` means that it is not
                given.
            temperature_scale: The temperature unit of the run. A physics whose
                temperature is θ₀ states it in the case's units as
                ``θ₀ · temperature_scale``.
            units: The unit system. A physics whose parameters depend on the physical
                units of the case uses it. The compressible gas constant is one such
                parameter. The other physics ignore it.

        Returns:
            The parameters of the run.

        Raises:
            NotImplementedError: Always, for the base class.
        """
        raise NotImplementedError(
            f"{cls.__name__} does not implement from_case_parameters; use a concrete PhysicsParameters type."
        )

    @classmethod
    def eos_temperature_scale(
        cls,
        parameters: CaseT | None,
        *,
        length: float,
        time: float,
        units: UnitSystem | None = None,
    ) -> float | None:
        """
        Return the temperature scale that the equation of state of this physics pins.

        A physics whose equilibrium weights depend nonlinearly on the lattice temperature
        cannot treat it as a free gauge. The class answers, so that the context can settle
        the scales before any physics or parameters exist. A physics whose temperature is
        the lattice variance θ₀ pins ``C_u² = (length / time)²``. At that scale its gas
        constant is 1.

        Args:
            parameters: The authored parameters. This base implementation ignores them.
            length: The length scale of the run.
            time: The time scale of the run.
            units: The unit system. This base implementation ignores it.

        Returns:
            The scale, or ``None`` if the physics pins none.
        """
        del parameters, units
        return (length / time) ** 2 if cls.lattice_variance else None


@dataclass(frozen=True, slots=True)
class ViscousPhysicsParameters(BasePhysicsParameters[CaseT], abc.ABC):
    """
    Physics parameters that settle a lattice kinematic viscosity on a grid.

    One constant BGK time relaxes such a physics. The acoustic, shallow-water and
    isothermal physics are of this kind.
    """

    @abc.abstractmethod
    def resolve_kinematic_viscosity(self, length: Tensor) -> Tensor:
        """
        Resolve the lattice viscosity ``nu_l``.

        The case authors ``nu_l`` directly, or it is ``U L / Re``. Here ``L`` is the length
        that the Reynolds number is measured on.

        Args:
            length: The length ``L`` that the Reynolds number is measured on, in the
                solver's units.

        Returns:
            The lattice kinematic viscosity.
        """


@dataclass(frozen=True, slots=True)
class IsothermalPhysicsParameters(ViscousPhysicsParameters[CaseT]):
    """
    The isothermal, lattice-pinned thermodynamics.

    The weakly compressible and MHD physics use them.

    ``temperature`` is the lattice variance θ₀ in the case's units, a velocity squared.
    ``R_specific`` and ``specific_heat_ratio`` are 1. The sound speed and ``velocity_init``
    derive from them and from ``mach``. The base class adds ``reference``.

    Args:
        mach: The freestream Mach number, dimensionless.
        temperature: The lattice variance θ₀, in the case's units.
        R_specific: The gas constant that pins ``cs² = γ R T``.
        specific_heat_ratio: The ratio of specific heats γ. The weakly compressible
            physics sets it to 1, and MHD reads it from the case.
    """

    lattice_variance: ClassVar[bool] = True

    mach: Tensor
    temperature: Tensor
    R_specific: Tensor
    specific_heat_ratio: Tensor

    @property
    def reference_temperature(self) -> Tensor:
        """The lattice temperature, which an isothermal physics states itself."""
        return self.temperature

    @property
    def fluid_sound_speed(self) -> Tensor:
        """The sound speed ``sqrt(γ R_specific T)``."""
        return torch.sqrt(self.temperature * self.R_specific * self.specific_heat_ratio)

    @property
    def velocity_init(self) -> Tensor:
        """The initial speed ``mach * fluid_sound_speed``."""
        return self.mach * self.fluid_sound_speed

    @override
    def similarity(self) -> SimilarityParameters:
        """
        Return the Mach number that the case states.

        Returns:
            The groups. Only the Mach number is set.
        """
        return SimilarityParameters.stated(mach=self.mach)

    @override
    def default_convection_velocity(self, *, lattice_temperature: float) -> float:
        """
        Return the isothermal sound speed as the fallback convection speed.

        Args:
            lattice_temperature: The temperature of the lattice. The method does not read
                it.

        Returns:
            The fluid sound speed, in the units of the case.
        """
        del lattice_temperature
        return float(self.fluid_sound_speed)


class PhysicsParametersView(Mapping[str, Any]):
    """
    A live, read-only view of the parameters of a context, keyed by name.

    Components are built once and hold this view and not a snapshot. They therefore read
    the parameters in whichever units the context is in. These are the units of the solver
    inside a bracket and the units of the case outside one.

    Args:
        context: The context whose ``physics_parameters`` the view reads.
    """

    __slots__ = ("_context",)

    def __init__(self, context: NeurdeContext) -> None:
        self._context = context

    def _current(self) -> Mapping[str, Any]:
        return self._context.physics_parameters.as_mapping()

    def __getitem__(self, key: str) -> Any:  # noqa: ANN401
        return self._current()[key]

    def __iter__(self) -> Iterator[str]:
        return iter(self._current())

    def __len__(self) -> int:
        return len(self._current())

    def __repr__(self) -> str:
        return f"PhysicsParametersView({self._current()!r})"

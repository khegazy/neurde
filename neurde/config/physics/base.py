# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Define the shared shapes of the ``physics:`` block and the PHYSICS_CONFIGS registry.

The shapes are BaseParameters, PhysicsBlockConfig and PhysicsRunPolicies. This file is
separate because each physics config subclasses it and registers into it, and
:mod:`neurde.physics_schemes` reads it.

The ``physics:`` block holds the ``parameters`` of a physics and the keys around them
(YAML and compose).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar, Literal

from pydantic import BaseModel, ConfigDict

from neurde.config.components.forcing import ForcingTermConfig
from neurde.config.variants import Variants


def reject_fluid_gas_constant_inputs(
    data: object, physics_label: str, parameters: type[BaseModel]
) -> object:
    """
    Refuse ``molar_mass`` and ``fluid`` in the parameters of an isothermal physics.

    ``molar_mass`` and ``fluid`` resolve a physical specific gas constant. They apply
    only to the ``compressible_fluids`` ideal-gas equation of state. An isothermal
    physics takes its sound speed from the lattice. The message names what the
    ``parameters`` model has in their place: an ``R_specific`` field (a lattice
    constant that a case may set), or neither (the sound speed is the lattice's).

    Args:
        data: The raw parameters block before validation. Only a mapping is checked.
        physics_label: The name of the physics, for the error message.
        parameters: The parameters model of the physics, whose fields the message reads.

    Returns:
        ``data``, unchanged.

    Raises:
        ValueError: If ``data`` is a mapping that has ``molar_mass`` or ``fluid``.
    """
    if isinstance(data, dict):
        present = [key for key in ("molar_mass", "fluid") if key in data]
        if present:
            fields = parameters.model_fields
            if "R_specific" in fields:
                instead = (
                    "set R_specific, the lattice gas constant in "
                    "cs^2 = gamma * R_specific * theta, if you need a "
                    "non-default value"
                )
            else:
                instead = (
                    "this physics has no gas-constant field, because its sound "
                    "speed is the lattice's"
                )
            raise ValueError(
                f"{physics_label} parameters may not set {present}: "
                "molar_mass / fluid resolve a physical specific gas constant "
                "(R_specific = R_universal / molar_mass) and only apply to the "
                "compressible_fluids ideal-gas equation of state "
                "(p = rho * R_specific * T). This physics is isothermal, so its "
                "sound speed is a lattice constant and not a fluid property. "
                f"Remove {' and '.join(present)}; {instead}."
            )
    return data


class BaseReferenceSpec(BaseModel):
    """The base of the reference-state block of a physics."""

    model_config = ConfigDict(extra="forbid")


class BaseParameters(BaseModel):
    """The fields common to every physics' authored ``parameters`` block."""

    # The physics dimension, 1, 2 or 3. When unset, it is the rank of the grid. It must
    # not exceed that rank, so a one-dimensional problem on a strip states 1. A physics
    # with `out_of_plane` may exceed it: 3 on a two-dimensional grid is a flow of three
    # components that varies along two axes.
    dimension: Literal[1, 2, 3] | None = None

    out_of_plane: ClassVar[bool] = False
    """
    Whether the physics may carry more components than the grid has axes.

    A vector field of such a physics has ``dimension`` components, which may exceed the
    rank of the grid. The fields vary along the axes of the grid alone.
    """

    convection_velocity: str | float | None = None
    """
    The speed that the convection clock is read against.

    It is a number or a selector, such as ``fluid_sound_speed``. When unset, the default
    of the physics applies.
    """

    @classmethod
    def validate_compose_closed(cls, parameters: BaseParameters) -> BaseParameters:
        """
        Re-check the block after freestream closure and ``parameters_calculator`` hooks.

        The default re-runs the Pydantic validators on a round-trip dump. A physics
        overrides it when freestream closure or hooks can fill fields that stay optional
        at the first YAML parse.

        Args:
            parameters: The parameters block after compose closure.

        Returns:
            The validated parameters.
        """
        return cls.model_validate(parameters.model_dump(exclude_none=True))


def require_physics_dimension(parameters: BaseParameters) -> int:
    """
    Return the physics dimension after compose closure.

    :func:`~neurde.physics_schemes.base.parameters.complete_parameters` and
    ``build_context`` close the block. The lift to runtime ``PhysicsParameters`` must
    not infer the dimension from the velocity set. Pseudo-1D problems use a lower
    physics dimension on a higher-dimensional mesh.

    Args:
        parameters: The parameters block after compose closure.

    Returns:
        The number of physics dimensions, 1, 2 or 3.

    Raises:
        ValueError: If ``parameters.dimension`` is not set.
    """
    if parameters.dimension is None:
        raise ValueError(
            "physics.parameters.dimension must be set before lift to physics parameters "
            "(compose stamps it from the mesh when not authored)."
        )
    return parameters.dimension


class PhysicsBlockConfig(BaseModel):
    """
    The common optional keys of every ``physics:`` preset.

    The physics floats live in the ``*Parameters`` of each physics
    (``neurde/config/physics/<name>.py``). The block of a physics fixes ``type`` and
    ``parameters`` to its own model. It wraps them with the sibling YAML (forcing, IO
    lists). :mod:`neurde.config.components.physics` assembles the discriminated union.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    type: str
    """Which physics: the tag of the model that reads the block."""
    # The authored parameters, a model that each physics narrows. A run needs them,
    # because completing the parameters refuses `None`.
    parameters: BaseParameters | None = None
    # The derived variables to compute after the observables of every step, by name, such as
    # the vorticity. `None` asks for none.
    output_variables: list[str] | None = None
    # The force or source that acts on the run, selected by its `type`. `None` means no
    # forcing.
    forcing_term: ForcingTermConfig | None = None


PHYSICS_CONFIGS = Variants("physics", PhysicsBlockConfig)
"""The models a ``physics:`` block can be, by ``type``: a physics registers its own."""


@dataclass(frozen=True, slots=True)
class PhysicsRunPolicies:
    """
    The authored fields that the frozen ``*PhysicsParameters`` do not store.

    They are non-parameter physics knobs, selectors and policies, which the run copies
    once at bind.

    Args:
        convection_velocity: The ``convection_velocity`` of the authored parameters.
    """

    # The speed that the convection clock reads against, copied from the authored
    # parameters at bind. `None` takes the default of the physics.
    convection_velocity: str | float | None = None

    @classmethod
    def from_case_parameters(
        cls, parameters: BaseParameters | None
    ) -> PhysicsRunPolicies:
        """
        Copy the run policies out of the authored parameters of a case.

        Args:
            parameters: The authored parameters, or None when the case has none.

        Returns:
            The policies. They are all unset when ``parameters`` is None.
        """
        if parameters is None:
            return cls()
        return cls(
            convection_velocity=parameters.convection_velocity,
        )

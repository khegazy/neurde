# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
What one variable of a run is.

A contributor declares the variables that it introduces as ``VariableSpec`` values. The
contributor is the core table, a physics, a solver or a component. It uses only facts
that the config provides. Nothing has to be constructed before the table can be built.
So the context can be assembled in one pass.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from enum import Enum
from typing import Final, Literal

from neurde.fields.constants import VECTOR_OBSERVABLES, CatalogPartition
from neurde.units.dimension import UnitDimension

type FramePolicy = Literal["convert", "lattice_native", "passthrough"]
"""
How `units_norm` treats a variable.

- `convert`: dimensional, converted between unit systems. Needs a label and a
  factor from whichever contributor introduced it.
- `lattice_native`: already in lattice units whatever the run's unit system is.
- `passthrough`: dimensionless, or a diagnostic with no unit.
"""


class NotDeclared(Enum):
    """The marker of a spec that leaves its dimension to another table."""

    NOT_DECLARED = "not declared"


NOT_DECLARED: Final = NotDeclared.NOT_DECLARED
"""
The ``dimension`` of a variable whose dimension the spec does not state.

The core table of ``neurde/units/quantities.py`` or the ``unit_dimensions`` of a model
holds it. ``None`` is not this marker: it states that the variable is a pure number.
"""


@dataclass(frozen=True, slots=True)
class VariableSpec:
    """
    One variable: its name, the partition it lives in and how it is treated.

    Args:
        name: The name of the variable.
        partition: The partition that the variable lives in.
        frame_policy: How ``units_norm`` treats the variable. See ``FramePolicy``.
        components: The components at each cell: one for each axis for a vector, such as
            a velocity, a momentum or a magnetic field, and one for anything else.
        record: Whether a rollout file records the variable.
        forecast: Whether the forecast that a rollout keeps in memory records the variable
            though a file does not. A loss that scores a step of the rollout reads it.
        owner: The contributor that introduced the variable, named in conflict messages.
            It is not part of the comparison. Two contributors that state a variable
            alike agree, whoever they are.
        dimension: The unit dimension of the variable, or ``None`` for a pure number. The
            unit table takes it when the contributor declares the variable, so the
            dimension is stated once, beside the name. ``NOT_DECLARED`` leaves it to the
            core table or to ``unit_dimensions``. It is not part of the comparison,
            because the unit table refuses two contributors that state different
            dimensions for one name.
    """

    name: str
    partition: CatalogPartition
    frame_policy: FramePolicy = "passthrough"
    components: int = 1
    record: bool = True
    forecast: bool = False
    owner: str = field(default="", compare=False)
    dimension: UnitDimension | None | NotDeclared = field(
        default=NOT_DECLARED, compare=False
    )


def declared_dimensions(
    specs: Iterable[VariableSpec],
) -> Mapping[str, UnitDimension | None]:
    """
    Collect the dimensions that specs state, by variable name.

    Args:
        specs: The specs of one contributor.

    Returns:
        The dimension of each spec that states one. A spec with ``NOT_DECLARED`` is
        left out.
    """
    return {
        spec.name: spec.dimension
        for spec in specs
        if not isinstance(spec.dimension, NotDeclared)
    }


def population(
    name: str,
    *,
    owner: str,
    components: int = 0,
    record: bool = True,
    forecast: bool = False,
) -> VariableSpec:
    """
    Declare a population, scalar unless *components* gives it a component axis.

    A population carries the dimension of the moment that it reconstructs, so the units
    always convert it between unit systems.

    Args:
        name: The name of the population.
        owner: The contributor that declares it.
        components: The number of components of a vector population. 0 for a scalar.
        record: Whether a rollout file records it.
        forecast: Whether the in-memory forecast of a rollout records it though a file
            does not.

    Returns:
        The spec, in the ``dists`` partition.
    """
    return VariableSpec(
        name,
        "dists",
        "convert",
        components=components or 1,
        record=record,
        forecast=forecast,
        owner=owner,
    )


def observable(
    name: str,
    D: int,
    *,
    owner: str,
    vector: bool = False,
    frame_policy: FramePolicy = "convert",
    record: bool = True,
    dimension: UnitDimension | None | NotDeclared = NOT_DECLARED,
) -> VariableSpec:
    """
    Declare a macroscopic field, with a component axis when *vector* is true.

    Args:
        name: The name of the observable.
        D: The number of spatial axes. A vector has this many components.
        owner: The contributor that declares it.
        vector: Whether the field has one component for each axis.
        frame_policy: How ``units_norm`` treats the variable.
        record: Whether a rollout file records it.
        dimension: The unit dimension of the field. See ``VariableSpec.dimension``.

    Returns:
        The spec, in the ``observables`` partition.
    """
    return VariableSpec(
        name,
        "observables",
        frame_policy,
        components=D if vector else 1,
        record=record,
        owner=owner,
        dimension=dimension,
    )


def mesoscopic(
    name: str,
    *,
    owner: str,
    record: bool = False,
    components: int = 0,
) -> VariableSpec:
    """
    Declare a mesoscopic scalar that the step carries between collide and stream.

    With *components* it is a vector of that many components, one for each axis.
    Relaxation scales, collision outputs and solver diagnostics are all ratios of
    lattice quantities. So they are dimensionless whatever the unit system of the run.

    Args:
        name: The name of the variable.
        owner: The contributor that declares it.
        record: Whether a rollout file records it.
        components: The number of components of a vector. 0 for a scalar.

    Returns:
        The spec, in the ``mesoscopic`` partition, with the frame policy
        ``passthrough`` and no dimension.
    """
    return VariableSpec(
        name,
        "mesoscopic",
        "passthrough",
        components=components or 1,
        record=record,
        owner=owner,
        dimension=None,
    )


def forcing_field(
    name: str,
    D: int,
    *,
    owner: str,
    vector: bool = False,
    frame_policy: FramePolicy = "convert",
    record: bool = False,
    dimension: UnitDimension | None | NotDeclared = NOT_DECLARED,
) -> VariableSpec:
    """
    Declare what the forcing pipeline produced this step.

    A source term has the spatial shape of the run. A driven law parameter is a 0-d
    scalar that a runtime-control track wrote. The run records it so that the drive is
    on disk. Both are outputs. The IBM manager and the forcing law both contribute to
    the momentum source, and the populations read the sum. That is why they are a
    partition and not members of the classes that make them.

    Args:
        name: The name of the variable.
        D: The number of spatial axes. A vector has this many components.
        owner: The contributor that declares it.
        vector: Whether the field has one component for each axis.
        frame_policy: How ``units_norm`` treats the variable.
        record: Whether a rollout file records it.
        dimension: The unit dimension of the variable. See ``VariableSpec.dimension``.

    Returns:
        The spec, in the ``forcing`` partition.
    """
    return VariableSpec(
        name,
        "forcing",
        frame_policy,
        components=D if vector else 1,
        record=record,
        owner=owner,
        dimension=dimension,
    )


type ObstacleKind = Literal["mask", "pose", "markers", "scalar"]
"""
What shape one obstacle variable has.

`mask` is per cell, `pose` is one obstacle's ``(D,)`` position or velocity, `markers`
is an immersed obstacle's ``(N, D)`` marker array, and `scalar` is a 0-d driven
parameter such as a radius a runtime-control track is ramping.
"""


def obstacle_field(
    name: str,
    D: int,
    *,
    owner: str,
    kind: ObstacleKind = "mask",
    frame_policy: FramePolicy = "convert",
    record: bool = False,
) -> VariableSpec:
    """
    Declare where the obstacles are this step: masks, poses, markers or driven radii.

    Args:
        name: The name of the variable.
        D: The number of spatial axes. A pose or a marker array has this many
            components.
        owner: The contributor that declares it.
        kind: The shape of the variable. See ``ObstacleKind``.
        frame_policy: How ``units_norm`` treats the variable.
        record: Whether a rollout file records it.

    Returns:
        The spec, in the ``obstacles`` partition.
    """
    return VariableSpec(
        name,
        "obstacles",
        frame_policy,
        components=D if kind in ("pose", "markers") else 1,
        record=record,
        owner=owner,
    )


FLUID_MASK: Final = "fluid_mask"
"""The obstacle field that is true, or 1, in a fluid cell and false, or 0, elsewhere."""


def fluid_mask_field(D: int, *, owner: str) -> VariableSpec:
    """
    Declare ``fluid_mask``, the fluid cells of the step: a pure number, never converted.

    The wall manager, the surrogate's obstacles and a collision that trains alone each
    declare it, from this one spec.

    Args:
        D: The number of spatial axes.
        owner: The contributor that declares it.

    Returns:
        The spec, in the ``obstacles`` partition, with no dimension.
    """
    return VariableSpec(
        FLUID_MASK,
        "obstacles",
        "passthrough",
        components=1,
        record=False,
        owner=owner,
        dimension=None,
    )


def boundary_field(
    name: str,
    *,
    owner: str,
    frame_policy: FramePolicy = "passthrough",
    record: bool = False,
) -> VariableSpec:
    """
    Declare what the domain boundaries produced this step.

    The variable is a driven face value, such as an inlet velocity that a track ramps.
    It carries the dimension of the quantity that it drives. The run records it so that
    the drive is on disk.

    Args:
        name: The name of the variable.
        owner: The contributor that declares it.
        frame_policy: How ``units_norm`` treats the variable.
        record: Whether a rollout file records it.

    Returns:
        The spec, in the ``boundary`` partition.
    """
    return VariableSpec(name, "boundary", frame_policy, record=record, owner=owner)


def observable_label_channels(
    label: str, *, spatial_dim: int, declared: Iterable[VariableSpec] = ()
) -> int:
    """
    Count the channels of a plain observable tensor key.

    The declared variables of a physics say how many components each one has. A label
    that none of them declares is a vector if it is one of the vector observables
    (``velocity``, ``momentum_density`` and ``magnetic_field``). It then has one
    component for each spatial axis.

    Args:
        label: The key of the observable.
        spatial_dim: The number of spatial axes.
        declared: The variables that the physics declares.

    Returns:
        The number of channels.
    """
    for spec in declared:
        if spec.name == label:
            return spec.components
    return spatial_dim if label in VECTOR_OBSERVABLES else 1

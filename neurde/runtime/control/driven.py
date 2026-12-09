# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The variables that a case's runtime-control bindings add to a run.

A track that drives a forcing knob or a domain face produces a number at each step that
nothing else produces. A reader cannot rebuild it from the rollout. So the applied value
goes on disk beside the fields it shaped.

The names are the case's own, one for each bound face or knob. So this file declares
them from the bindings and not from a fixed table, and it names their dimension for the
same reason. ``solver.py`` imports it to seal the variables into the catalog. It is
separate from ``targets.py``, which imports neither the variable catalog nor the unit
table.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence

from neurde.fields.variables.spec import (
    VariableSpec,
    boundary_field,
    forcing_field,
    obstacle_field,
)
from neurde.obstacles.identity import (
    obstacle_output_key,
)
from neurde.runtime.control.targets import (
    BoundaryFaceTarget,
    ForcingParamTarget,
    GeometryParamTarget,
    compile_binding_slots,
)
from neurde.units.dimension import DIMENSIONLESS, INVERSE_TIME, LENGTH, UnitDimension
from neurde.units.quantities import CORE_QUANTITIES

OWNER = "runtime_control"

# A law's knobs are not core quantities, so their dimension is named here. A source's
# gain and angle are pure numbers. Its position is a length, in the case's units.
FORCING_PARAM_DIMENSIONS: Mapping[str, UnitDimension] = {
    "rate": INVERSE_TIME,
    "gain": DIMENSIONLESS,
    "angle": DIMENSIONLESS,
    "position": LENGTH,
}


def boundary_face_key(target: BoundaryFaceTarget) -> str:
    """
    Name the recorded variable of one driven face value.

    The name is flat. ``boundary.x.low.velocity.y`` is recorded as ``x_low_velocity_y``,
    because a dotted name would be a nested group, and nothing else in the layout has
    one.

    Args:
        target: The face target of a binding.

    Returns:
        The axis, side, parameter and component joined with underscores.
    """
    parts = [target.axis, target.side, target.param]
    if target.component is not None:
        parts.append(target.component)
    return "_".join(parts)


def _iter_targets(bindings: Sequence[object], *, D: int) -> Iterator[object]:
    """Yield the compiled slot target of every binding that has a string target."""
    for binding in bindings:
        target = getattr(binding, "target", None)
        if not isinstance(target, str):
            continue
        for _, compiled in compile_binding_slots(target, spatial_ndim=D):
            yield compiled


def driven_declarations(
    bindings: Sequence[object], *, D: int
) -> tuple[tuple[VariableSpec, ...], Mapping[str, UnitDimension]]:
    """
    List the variables that the bindings of a case drive, and the dimension of each.

    A driven value is authored in the case's frame, so it is converted like any other
    value. The specs are for the catalog. The dimensions are what ``Units.update``
    needs, so that each variable gets both a label and a conversion factor.

    Args:
        bindings: The authored bindings. An entry without a string ``target`` is
            skipped.
        D: Number of spatial axes of the run.

    Returns:
        The variable specs to seal into the catalog, and the dimension of each driven
        variable by its recorded name.

    Raises:
        ValueError: If a driven forcing knob has no entry in
            ``FORCING_PARAM_DIMENSIONS``, or a driven face parameter is not a core
            quantity.
    """
    specs: list[VariableSpec] = []
    dimensions: dict[str, UnitDimension] = {}

    for target in _iter_targets(bindings, D=D):
        if isinstance(target, ForcingParamTarget):
            if target.key in dimensions:
                continue
            dimension = FORCING_PARAM_DIMENSIONS.get(target.param)
            if dimension is None:
                raise ValueError(
                    f"forcing.params.{target.param} has no declared dimension; "
                    "add one to FORCING_PARAM_DIMENSIONS so the driven value can "
                    "be converted and recorded"
                )
            dimensions[target.key] = dimension
            specs.append(forcing_field(target.key, D, owner=OWNER, record=True))
            continue
        if isinstance(target, BoundaryFaceTarget):
            key = boundary_face_key(target)
            if key in dimensions:
                continue
            dimension = CORE_QUANTITIES.get(target.param)
            if dimension is None:
                raise ValueError(
                    f"boundary face parameter {target.param!r} is not a core "
                    "quantity, so a driven value of it has no dimension to be "
                    "recorded with"
                )
            dimensions[key] = dimension
            specs.append(
                boundary_field(key, owner=OWNER, frame_policy="convert", record=True)
            )
            continue
        if isinstance(target, GeometryParamTarget) and target.axis is None:
            # A driven scalar on an obstacle -- a radius a track is ramping. Vector
            # geometry params are corners of a box, which the pose already says.
            key = obstacle_output_key(target.geometry_id, target.param)
            if key in dimensions:
                continue
            dimensions[key] = CORE_QUANTITIES.get(target.param) or LENGTH
            specs.append(
                obstacle_field(key, D, owner=OWNER, kind="scalar", record=True)
            )

    return tuple(specs), dimensions


__all__ = [
    "FORCING_PARAM_DIMENSIONS",
    "boundary_face_key",
    "driven_declarations",
]

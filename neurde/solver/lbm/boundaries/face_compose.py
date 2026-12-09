# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Build the domain boundary policy of an LBM case from its ``boundary_conditions``.

:func:`build_domain_boundaries` is the entry point the solver calls. It lowers the
case's :class:`~neurde.config.common.boundary_conditions.BoundaryConditions` to boundary
objects with :func:`build_boundary_objects_from_faces` and wraps them in a
:class:`~neurde.solver.lbm.boundaries.wrapper.BoundaryWrapper`. Outside the tests, only
:func:`build_domain_boundaries` calls the first step, so both steps share one file.
:func:`~neurde.obstacles.loader.load_case_obstacles` supplies the obstacle geometries.

``Periodic`` is not a domain condition. The streaming operator implements periodicity,
so the wrapper only records which axes wrap. Primary face conditions live under
``neurde.solver.lbm.boundaries.domain`` and sponges under ``modifiers/``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from neurde.config.common.boundary_conditions import (
    BoundaryConditions,
    BoundaryFace,
    FaceSpec,
)
from neurde.config.plugins import ensure_package_plugins
from neurde.solver.lbm.boundaries.modifiers.face_absorbing_sponge import (
    FaceAbsorbingSponge,
)
from neurde.solver.lbm.boundaries.registry import LBM_BOUNDARY_REGISTRY
from neurde.solver.lbm.boundaries.wrapper import BoundaryWrapper
from neurde.utils.layout import SPATIAL_AXIS_NAMES

if TYPE_CHECKING:
    from neurde.context.numeric import Numeric
    from neurde.solver.lbm.boundaries.base import BaseBoundary


def build_boundary_objects_from_faces(
    boundary_conditions: BoundaryConditions,
    *,
    n_spatial_dims: int,
    numeric: Numeric,
) -> tuple[list[BaseBoundary], FaceAbsorbingSponge | None]:
    """
    Build the primary conditions of the case's faces and the sponge they ask for.

    Faces of one type with the same keys become one boundary object over all of them.
    The grouping and the LBM index compilation happen only here, through
    :meth:`~neurde.solver.lbm.boundaries.base.BaseBoundary.from_face_specs`.

    Args:
        boundary_conditions: The case's ``boundary_conditions``.
        n_spatial_dims: Number of spatial axes.
        numeric: The run's precision and device.

    Returns:
        The :class:`BaseBoundary` instances, with the ones that apply last at the end,
        and the one :class:`FaceAbsorbingSponge` that the faces ask for. The sponge is
        ``None`` when no face asks for one.

    Raises:
        ValueError: If a face type is a finite-volume-only face condition and not an LBM one, or
            no LBM boundary class is registered under the type of a face.
    """
    ensure_package_plugins("neurde.solver.lbm.boundaries")

    domain_faces = boundary_conditions.faces(n_spatial_dims)
    for domain_face in domain_faces:
        if "lbm" not in domain_face.spec.families:
            axis = SPATIAL_AXIS_NAMES[domain_face.face.axis]
            raise ValueError(
                f"boundary_conditions.{axis}.{domain_face.face.side} type "
                f"{domain_face.spec.type!r} is a finite-volume face BC; not supported for LBM"
            )

    by_type: dict[str, dict[BoundaryFace, list[FaceSpec]]] = {}
    for domain_face in domain_faces:
        spec = domain_face.spec
        by_type.setdefault(spec.type, {}).setdefault(spec.without_sponge(), []).append(
            domain_face.face
        )

    conditions: list[BaseBoundary] = []
    for face_type, groups in by_type.items():
        boundary_class = LBM_BOUNDARY_REGISTRY.get(face_type)
        if boundary_class is None:
            raise ValueError(
                f"No LBM boundary class is registered for face type {face_type!r}; "
                f"the registered ones are {sorted(LBM_BOUNDARY_REGISTRY)}. A face "
                "registers its class with register_lbm_boundary"
            )
        for spec, faces in groups.items():
            conditions.append(
                boundary_class.from_face_specs(
                    n_spatial_dims,
                    faces,
                    numeric=numeric,
                    **spec.lbm_kwargs(),
                )
            )

    conditions.sort(key=lambda condition: condition.applies_last)
    sponge_faces = tuple(boundary_conditions.sponge_faces(n_spatial_dims))
    sponge = (
        FaceAbsorbingSponge(
            N_spatial_dims=n_spatial_dims, numeric=numeric, faces=sponge_faces
        )
        if sponge_faces
        else None
    )
    return conditions, sponge


def build_domain_boundaries(
    boundary_conditions: BoundaryConditions,
    *,
    n_spatial_dims: int,
    numeric: Numeric,
) -> BoundaryWrapper | None:
    """
    Build a :class:`BoundaryWrapper` from the case's ``boundary_conditions``.

    Each ``x``, ``y`` or ``z`` face on the ``low`` or ``high`` side declares one
    ``type`` and an optional nested ``absorbing`` sponge. A case with no faces beyond
    ``Periodic`` has nothing to build.

    Args:
        boundary_conditions: The case's ``boundary_conditions``.
        n_spatial_dims: Number of spatial axes.
        numeric: The run's precision and device. Every condition builds its tensors in
            them.

    Returns:
        The wrapper, or ``None`` when the case has no condition and no sponge.
    """
    conditions, sponge = build_boundary_objects_from_faces(
        boundary_conditions, n_spatial_dims=n_spatial_dims, numeric=numeric
    )
    if not conditions and sponge is None:
        return None
    return BoundaryWrapper(
        conditions,
        numeric,
        sponge=sponge,
        periodic_dimensions=list(boundary_conditions.periodic_axes),
    )


__all__ = ["build_boundary_objects_from_faces", "build_domain_boundaries"]

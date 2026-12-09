# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The resolution of a case's ``boundary_conditions`` to the finite-volume axis map.

The initialization loader and the Hydra case check import this file. It is separate from
``state.py``, which holds the resolved faces and does not import their resolution.

A case declares ``Periodic`` and the ``low`` and ``high`` faces of each axis ``x``, ``y``
and ``z`` (:class:`~neurde.config.common.boundary_conditions.BoundaryConditions`).
:func:`resolve_finite_volume_axis_map` resolves them to ``{x: (low, high), ...}`` of
:data:`~neurde.config.common.boundary_conditions.GhostSpec`. The result goes on
:class:`~neurde.solver.finite_volume.boundaries.state.BoundaryState`. An ``absorbing`` sponge
exists in the LBM only, and a face that states one is refused.

The LBM shares ``type: inlet``. The finite-volume solver expands it to ``fixed_state`` with an explicit
``state`` or with freestream observables (``velocity_init``, or Mach and the reference).
With ``mass: free`` it expands to ``fixed_velocity``. The face states the velocity, and
the mass is that of the cell beside the face.

The behaviour that is registered under the ``type`` of a face resolves it
(:func:`~neurde.solver.finite_volume.boundaries.registry.finite_volume_face`), so a face that a plugin adds
resolves as a built-in does. A face whose ``families`` lack ``finite_volume`` is refused by name.
"""

from __future__ import annotations

from neurde.config.common.boundary_conditions import (
    BoundaryConditions,
    FaceBC,
    FaceSpec,
    FiniteVolumeBoundaryConditionError,
    GhostSpec,
    NestedSpec,
    PeriodicFace,
)
from neurde.physics_schemes.base.freestream import FreestreamContext
from neurde.solver.finite_volume.boundaries.registry import finite_volume_face
from neurde.utils.layout import SPATIAL_AXIS_NAMES


def _assign_face(
    axes: dict[str, list[GhostSpec | None]],
    *,
    dim: int,
    boundary: int,
    spec: GhostSpec,
    label: str,
) -> None:
    if dim < 0 or dim >= len(axes):
        raise FiniteVolumeBoundaryConditionError(
            f"{label} spatial dimension {dim} out of range for dim={len(axes)}"
        )
    axis_key = SPATIAL_AXIS_NAMES[dim]
    slot = axes[axis_key][boundary]
    if slot is not None:
        raise FiniteVolumeBoundaryConditionError(
            f"{label} conflicts with an existing BC on {axis_key} "
            f"{'low' if boundary == 0 else 'high'}"
        )
    axes[axis_key][boundary] = spec


def _resolve(
    spec: FaceBC | NestedSpec,
    *,
    face: FaceSpec,
    freestream: FreestreamContext,
    label: str,
) -> GhostSpec:
    """One authored face as the ghost spec the finite-volume step evaluates."""

    def nested(child: NestedSpec) -> GhostSpec:
        return _resolve(child, face=face, freestream=freestream, label=label)

    if spec.absorbing is not None:
        raise FiniteVolumeBoundaryConditionError(
            f"{label} states an absorbing sponge, which only the lattice Boltzmann "
            "solver has: the finite-volume step would run without it"
        )
    if "finite_volume" not in spec.families:
        raise FiniteVolumeBoundaryConditionError(
            f"{label} type {spec.type!r} is an LBM face BC; not supported for the finite-volume solver"
        )
    return finite_volume_face(spec.type).resolve(
        spec, face=face, freestream=freestream, label=label, nested=nested
    )


def _require_dimension(spec: GhostSpec | NestedSpec, *, dim: int) -> None:
    """
    Check that a spec, and each spec nested in it, fits *dim* spatial dimensions.

    A state ``(mass, *u, p)`` must have *dim* velocity components. The ghost cell has no
    velocity along an axis that the state leaves out.

    Raises:
        ValueError: If a spec needs more dimensions than *dim*, or a state has the wrong
            number of entries.
    """
    if dim < spec.min_dimension:
        raise ValueError(
            f"finite-volume solver BC {spec.type!r} is not supported for dimension {dim}. "
            f"It needs at least {spec.min_dimension} spatial dimensions."
        )
    behaviour = finite_volume_face(spec.type)
    for name, state in behaviour.states(spec).items():
        if len(state) != dim + 2:
            raise ValueError(
                f"finite-volume solver BC {spec.type!r}: {name} is (mass, *velocity, pressure), "
                f"{dim + 2} numbers on {dim} spatial dimensions; got {len(state)}"
            )
    for child in behaviour.children(spec):
        _require_dimension(child, dim=dim)


def resolve_finite_volume_axis_map(
    boundary_conditions: BoundaryConditions,
    *,
    spatial_dim: int,
    freestream: FreestreamContext | None = None,
) -> dict[str, tuple[GhostSpec, GhostSpec]]:
    """
    Resolve a case's face-first ``boundary_conditions`` to a finite-volume axis map.

    The function checks that every face of each active axis is present and that each
    spec fits *spatial_dim* dimensions. A ``type: inlet`` face expands to
    ``fixed_state``, with the ``state`` of the face or the ``freestream`` observables. With
    ``mass: free`` it expands to ``fixed_velocity``. A spec that needs more than *spatial_dim* dimensions raises ``ValueError``.

    Args:
        boundary_conditions: The authored faces and periodic axes of the case.
        spatial_dim: The number of spatial dimensions, 1, 2 or 3.
        freestream: The ambient observables that expand an inlet face. ``None`` is a
            :class:`~neurde.physics_schemes.base.freestream.FreestreamContext` with its
            defaults.

    Returns:
        The pair ``(low, high)`` of ghost specs of each axis, by axis name.

    Raises:
        FiniteVolumeBoundaryConditionError: If ``spatial_dim`` is not 1, 2 or 3, the case has no
            ``boundary_conditions``, or ``freestream`` has another dimension. It also
            raises if two entries set one face or an axis has one face only. It raises
            if an axis is missing, or a face states an absorbing sponge or an LBM face
            type.
    """
    if spatial_dim not in (1, 2, 3):
        raise FiniteVolumeBoundaryConditionError(
            f"spatial_dim must be 1, 2, or 3; got {spatial_dim}"
        )
    if boundary_conditions.is_empty:
        raise FiniteVolumeBoundaryConditionError(
            "finite-volume case requires boundary_conditions"
        )

    if freestream is not None and freestream.spatial_dim != spatial_dim:
        raise FiniteVolumeBoundaryConditionError(
            f"freestream.spatial_dim={freestream.spatial_dim} != "
            f"spatial_dim={spatial_dim}"
        )
    freestream_ctx = freestream or FreestreamContext(spatial_dim=spatial_dim)

    axes: dict[str, list[GhostSpec | None]] = {
        SPATIAL_AXIS_NAMES[i]: [None, None] for i in range(spatial_dim)
    }
    for axis in boundary_conditions.periodic_axes:
        for boundary in (0, 1):
            _assign_face(
                axes,
                dim=axis,
                boundary=boundary,
                spec=PeriodicFace(type="periodic"),
                label="Periodic",
            )

    for domain_face in boundary_conditions.faces(spatial_dim):
        face = domain_face.face
        label = f"{SPATIAL_AXIS_NAMES[face.axis]}.{face.side}"
        _assign_face(
            axes,
            dim=face.axis,
            boundary=face.boundary_index,
            spec=_resolve(
                domain_face.spec, face=face, freestream=freestream_ctx, label=label
            ),
            label=domain_face.spec.type,
        )

    out: dict[str, tuple[GhostSpec, GhostSpec]] = {}
    for axis_key, (low, high) in axes.items():
        if low is None and high is None:
            continue
        if low is None or high is None:
            missing = "low" if low is None else "high"
            raise FiniteVolumeBoundaryConditionError(
                f"boundary_conditions missing {axis_key} {missing} face"
            )
        _require_dimension(low, dim=spatial_dim)
        _require_dimension(high, dim=spatial_dim)
        out[axis_key] = (low, high)

    if len(out) != spatial_dim:
        raise FiniteVolumeBoundaryConditionError(
            f"expected BCs on {spatial_dim} axis(es), got {sorted(out)}"
        )
    return out


__all__ = ["resolve_finite_volume_axis_map"]

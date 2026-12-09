# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The staged sources at the faces of a pass, and the Wu characteristic face force.

The module averages the cell sources onto the interfaces. It also applies the characteristic
(Wu two-end) face force.

The sources that the step staged on the cells are ``scratch.grid_sf`` and ``grid_sg`` and the
:class:`~neurde.solver.finite_volume.forcing.staged.StagedForce` of the step. The face pass takes them
here into the face-canonical layout, as the face-normal MUSCL slots that its bar sample
reads.

The file is separate because it holds the force handling of the pass. ``component`` builds
the slots and ``muscl`` applies the characteristic force. The tensor functions of the samples
are in ``dugks.face_force``.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import TYPE_CHECKING

import torch

from neurde.config.common.boundary_conditions import PeriodicFace
from neurde.fields import Fields
from neurde.solver.finite_volume.forcing.staged import StagedForce
from neurde.solver.finite_volume.transport.dugks.face_axis import FaceAxis
from neurde.solver.finite_volume.transport.dugks.face_pass.stencil import ghost_strip
from neurde.solver.finite_volume.transport.dugks.face_stencil import (
    NormalStencilSlots,
    extend_fields_with_normal_ghosts,
    split_fields_normal_stencil,
    to_face_canonical,
)

if TYPE_CHECKING:
    from neurde.config.components.forcing import ForceCentering
    from neurde.solver.finite_volume.boundaries.state import BoundaryState
    from neurde.solver.finite_volume.collision.collision import FiniteVolumeCollision
    from neurde.solver.finite_volume.populations.kinetics import Kinetics
    from neurde.solver.finite_volume.step.step_scratch import StepScratch

Tensor = torch.Tensor


def normal_slots(
    face_axis: FaceAxis,
    field_map: Mapping[str, Tensor],
    boundary: BoundaryState,
    kinetics: Kinetics,
    aliases: Mapping[str, str] | None = None,
) -> dict[str, NormalStencilSlots]:
    """
    Split cell fields in face-canonical layout into MUSCL slots along the face normal.

    The ghost cells wrap on a periodic axis. Past a reflective face they are the mirror image
    of the cells at it. A force along the normal is then the opposite one across the wall,
    and none at it. No mass crosses it. :func:`ghost_strip` says which fields are vectors and
    which lie on the nodes of a population (*aliases*). Past any other face the ghost cells
    repeat the boundary cell.

    Args:
        face_axis: Geometry of the face normal.
        field_map: Cell fields by name, in face-canonical layout.
        boundary: Domain boundary of the run.
        kinetics: Kinetics of the run.
        aliases: Fields named by the label of the population that they lie on. Maps the field
            name to the label. ``None`` means none.

    Returns:
        The normal-stencil slots by field name.

    Raises:
        ValueError: If only one of the low and the high boundary on the normal is periodic.
    """
    spatial_axis = face_axis.normal_axis
    normal_dim = next(iter(field_map.values())).ndim - 1
    bc_low = boundary.face(spatial_axis, "low")
    bc_high = boundary.face(spatial_axis, "high")
    if isinstance(bc_low, PeriodicFace) != isinstance(bc_high, PeriodicFace):
        raise ValueError(
            f"Periodic {face_axis.axis_label} boundaries require "
            "both low and high to be periodic."
        )
    if isinstance(bc_low, PeriodicFace):
        extended = extend_fields_with_normal_ghosts(
            field_map, normal_dim=normal_dim, periodic=True
        )
    else:
        ghosts = {
            side: ghost_strip(
                field_map,
                side,
                bc=bc,
                kinetics=kinetics,
                axis=spatial_axis,
                dim=normal_dim,
                width=2,
                aliases=aliases,
            )
            for side, bc in (("low", bc_low), ("high", bc_high))
        }
        extended = extend_fields_with_normal_ghosts(
            field_map,
            ghost_low=ghosts["low"],
            ghost_high=ghosts["high"],
            normal_dim=normal_dim,
            periodic=False,
        )
    return split_fields_normal_stencil(
        extended, normal_dim=normal_dim, field_names=tuple(field_map)
    )


def characteristic_force_slots(
    face_axis: FaceAxis,
    fields: Fields,
    boundary: BoundaryState,
    kinetics: Kinetics,
    collision: FiniteVolumeCollision,
    *,
    dt: float | Tensor,
    centering: ForceCentering,
    scratch: StepScratch | None,
) -> tuple[
    NormalStencilSlots | None,
    NormalStencilSlots | None,
    dict[str, NormalStencilSlots] | None,
]:
    """
    Split ``grid_sf``, ``grid_sg`` and the relaxation times into face-normal slots.

    The relaxation times are those of each population that the sources drive
    (``population_taus``, by label). The function acts when
    ``force_centering=characteristic``. The face bar sampling can then apply the Wu two-end
    force without baking ``S`` into the cell bar-plus.

    Args:
        face_axis: Geometry of the face normal.
        fields: Cell fields.
        boundary: Domain boundary of the run.
        kinetics: Kinetics of the run.
        collision: The collision. It gives the relaxation times.
        dt: Step length.
        centering: Force centering of the run.
        scratch: Step scratch that holds ``grid_sf`` and ``grid_sg``. ``None`` means none.

    Returns:
        The slots of ``sf``, the slots of ``sg`` and the slots of the relaxation time by
        label. All three are ``None`` unless the centering is ``"characteristic"`` and the
        step staged a source.
    """
    if centering != "characteristic" or scratch is None:
        return None, None, None
    sf = scratch.grid_sf
    sg = scratch.grid_sg
    if sf is None and sg is None:
        return None, None, None

    storage_normal_dim = face_axis.storage_normal_dim
    like = sf if sf is not None else sg
    assert like is not None
    sources = kinetics.population_sources(
        "sf" if sf is not None else None, "sg" if sg is not None else None
    )
    field_map: dict[str, Tensor] = {}
    if sf is not None:
        field_map["sf"] = to_face_canonical(sf, storage_normal_dim)
    if sg is not None:
        field_map["sg"] = to_face_canonical(sg, storage_normal_dim)
    taus = collision.population_taus(fields, dt)
    for label in sources:
        # A relaxation time that is a constant of the physics is a scalar, not a field.
        tau = taus[label]
        tau = tau.expand(like.shape[0], 1, *like.shape[2:]) if tau.ndim == 0 else tau
        field_map[f"tau:{label}"] = to_face_canonical(tau, storage_normal_dim)
    slots = normal_slots(
        face_axis,
        field_map,
        boundary,
        kinetics,
        {name: label for label, name in sources.items()},
    )
    return (
        slots.get("sf"),
        slots.get("sg"),
        {label: slots[f"tau:{label}"] for label in sources},
    )


def face_staged_force(
    face_axis: FaceAxis,
    force: StagedForce | None,
    boundary: BoundaryState,
    kinetics: Kinetics,
) -> StagedForce | None:
    """
    Average the staged sources of the cells to the faces, in face-canonical layout.

    Args:
        face_axis: Geometry of the face normal.
        force: Staged sources on the cells. ``None`` when the step staged none.
        boundary: Domain boundary of the run.
        kinetics: Kinetics of the run.

    Returns:
        The sources at the faces. ``None`` when *force* is ``None``.
    """
    if force is None:
        return None
    storage_normal_dim = face_axis.storage_normal_dim
    cells = {
        name: to_face_canonical(value, storage_normal_dim)
        for name, value in (
            ("acceleration", force.acceleration),
            ("energy", force.energy),
            *((f"zeroth:{name}", rate) for name, rate in force.zeroth.items()),
        )
        if value is not None
    }
    slots = normal_slots(face_axis, cells, boundary, kinetics)
    faces = {name: 0.5 * (slot.left + slot.right) for name, slot in slots.items()}
    return StagedForce(
        dt=force.dt,
        acceleration=faces.get("acceleration"),
        energy=faces.get("energy"),
        zeroth={name: faces[f"zeroth:{name}"] for name in force.zeroth},
    )


def face_added_time(
    face_axis: FaceAxis,
    fields: Fields,
    boundary: BoundaryState,
    kinetics: Kinetics,
) -> Tensor | None:
    """
    Average the viscous time that the closures add to the cells to the faces.

    The cell time is ``mesoscopic["added_time"]``, which the collide writes. The result has
    the face-canonical layout. A face relaxes at the mean of the time of its two cells. The
    recovery then inverts what the bar-plus of the cells took.

    Args:
        face_axis: Geometry of the face normal.
        fields: Cell fields.
        boundary: Domain boundary of the run.
        kinetics: Kinetics of the run.

    Returns:
        The added time at the faces. ``None`` when the run has no closure.
    """
    added = fields.mesoscopic.get("added_time")
    if added is None:
        return None
    slots = normal_slots(
        face_axis,
        {"added": to_face_canonical(added, face_axis.storage_normal_dim)},
        boundary,
        kinetics,
    )
    return 0.5 * (slots["added"].left + slots["added"].right)


def apply_characteristic_face_force(
    bar: Mapping[str, Tensor],
    *,
    face: FaceAxis,
    step_dt: float | Tensor,
    force_sf: NormalStencilSlots | None,
    force_sg: NormalStencilSlots | None,
    force_tau: Mapping[str, NormalStencilSlots] | None,
    v_normal: Mapping[str, Tensor],
    velocities: Mapping[str, Tensor],
    half_dt: float | Tensor,
    use_muscl: bool,
    limit: Callable[[Tensor, Tensor], Tensor],
    kinetics: Kinetics,
) -> dict[str, Tensor]:
    """
    Add the Wu two-end force to the face bar populations from characteristic slots.

    The function weights the source of each population by ``bar_source_coeff`` of its own
    relaxation time at the face. That time is the mean of the times of its two cells
    (*force_tau*, by label). The cell bar-plus is force-free in this mode. The collide
    still uses the cell ``S``.

    Args:
        bar: Face bar populations by label.
        face: Geometry of the face normal.
        step_dt: Step length.
        force_sf: Slots of the staged ``sf`` source. ``None`` when not staged.
        force_sg: Slots of the staged ``sg`` source. ``None`` when not staged.
        force_tau: Slots of the relaxation time of each driven population, by label.
        v_normal: Normal velocity of the nodes, by label.
        velocities: Node velocities, by label, shape ``(B, Q, D, *face_spatial)``.
        half_dt: Half of the step length, ``dt / 2``.
        use_muscl: If true, the sample reconstructs the two ends with the limiter.
        limit: Slope limiter.
        kinetics: Kinetics of the run.

    Returns:
        The bar populations by label. They equal *bar* when no slots are staged.
    """
    slots = kinetics.population_sources(force_sf, force_sg)
    out = dict(bar)
    if not slots:
        return out

    from neurde.solver.finite_volume.forcing.sources.momentum import bar_source_coeff
    from neurde.solver.finite_volume.transport.dugks.face_force import (
        peculiar_face_characteristic_source,
    )

    assert force_tau is not None
    for label, force in slots.items():
        tau_face = 0.5 * (force_tau[label].left + force_tau[label].right)
        S_char = peculiar_face_characteristic_source(
            S_left=force.left,
            S_right=force.right,
            S_halo_left=force.m1 if use_muscl else None,
            S_halo_right=force.p2 if use_muscl else None,
            v_face=velocities[label],
            face=face,
            v_normal=v_normal[label],
            half_dt=half_dt,
            use_muscl=use_muscl,
            limit=limit,
        )
        out[label] = out[label] + bar_source_coeff(tau_face, step_dt) * S_char
    return out

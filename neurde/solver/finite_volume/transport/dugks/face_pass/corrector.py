# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The corrector of a face pass: the face state that the bar populations give.

The face starts from the state that the predictor seeds
(:func:`~neurde.solver.finite_volume.transport.dugks.face_pass.predictor.initial_face`).
The sample takes the bar populations of the face
(:func:`~neurde.solver.finite_volume.transport.dugks.face_pass.muscl.sample_bar`). The
corrector takes their observables as the state of the face ([@Kallikounis2022, Eqs. 49-51],
:func:`recover_face_corrector_observables`). A face whose recovered state is settled keeps
the predicted state. A face whose recovered state is non-physical keeps it too, and takes the
flux of its two cells
(:func:`~neurde.solver.finite_volume.transport.dugks.split_flux.split_face_flux`).

The file is separate because it is the one phase that turns the sampled populations into
the state of the face. ``FacePass`` composes it with the sample (``muscl``) and the
finalize (``finalize``).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from neurde.fields import Fields
from neurde.utils.layout import pin_velocity_components
from neurde.utils.tensor import broadcast_spatial_mask, dtype_eps

if TYPE_CHECKING:
    from neurde.solver.finite_volume.populations.kinetics import Kinetics
    from neurde.solver.finite_volume.transport.dugks.face_pass.context import (
        FacePassContext,
    )

Tensor = torch.Tensor

SETTLED_TOLERANCE = 1e-10
"""The change of each velocity component and of the temperature, from the predicted state
of a face to the recovered one, under which the face keeps the predicted state."""


@dataclass(frozen=True)
class FacePassPcResult:
    """
    The state of a face after the corrector, with the bar populations sampled in it.

    Args:
        bar_state: State of the face and the bar populations of the sample.
        step_dt: Step length.
        unbridged: Mask of the faces whose sample has no physical moments. The flux there is
            the flux-vector splitting of the two cells
            (:func:`~neurde.solver.finite_volume.transport.dugks.split_flux.split_face_flux`).
            ``None`` when there are none.
    """

    bar_state: Fields
    step_dt: float | Tensor
    unbridged: Tensor | None = None


def nonphysical_state_mask(
    density: Tensor,
    velocity: Tensor,
    temperature: Tensor,
    *,
    floor: float,
) -> Tensor:
    """
    Mark the non-physical states of the faces after a corrector update.

    The mask is true where an observable is not finite, the density is not positive, or the
    temperature is on the positivity floor. The corrector floors the temperature when the
    sampled populations leave no positive internal energy. A failed sample causes this,
    typically of a hot cell beside a much colder one.

    Args:
        density: The density of each face.
        velocity: The velocity of each face, with the components on axis 1.
        temperature: The temperature of each face.
        floor: The positivity floor of the temperature.

    Returns:
        A boolean mask with the shape of ``temperature``, true for a non-physical state.
    """
    at_floor = temperature <= floor * (1.0 + 8.0 * dtype_eps(temperature))
    return (
        ~torch.isfinite(density)
        | ~torch.isfinite(temperature)
        | (~torch.isfinite(velocity)).any(dim=1, keepdim=True)
        | (density <= 0)
        | at_floor
    )


def recover_face_corrector_observables(
    ctx: FacePassContext, face: Fields, kinetics: Kinetics
) -> Tensor:
    """
    Recover the corrector moments of the face from its bar populations.

    The moments are those of [@Kallikounis2022, Eqs. 49-51]. The function writes the face
    observables into *face* and holds the pinned velocity components of the geometry. A face
    keeps the density, the velocity and the temperature that it held before when its
    recovered state is non-physical (:func:`nonphysical_state_mask`) or settled. A settled
    face moves each velocity component and its temperature by less than
    :data:`SETTLED_TOLERANCE`.

    Args:
        ctx: Inputs of the pass.
        face: Face state. The function updates its observables in place.
        kinetics: Kinetics that gives the observables of the populations.

    Returns:
        The mask of the faces whose recovered state is non-physical.
    """
    mass = kinetics.populations.mass_observable
    predicted = {
        name: face.observables[name] for name in (mass, "velocity", "temperature")
    }
    kinetics.conserved_from_pops(
        face, shift=None if ctx.force is None else ctx.force.shift("face")
    )
    face.observables["velocity"] = pin_velocity_components(
        face.observables["velocity"], ctx.face.pinned_components
    )
    bad = nonphysical_state_mask(
        face.observables[mass],
        face.observables["velocity"],
        face.observables["temperature"],
        floor=ctx.config.floor,
    )
    du = torch.abs(face.observables["velocity"] - predicted["velocity"])
    dT = torch.abs(face.observables["temperature"] - predicted["temperature"])
    settled = (du < SETTLED_TOLERANCE).all(dim=1, keepdim=True) & (
        dT < SETTLED_TOLERANCE
    )
    keep = bad | settled
    for name in (mass, "temperature"):
        face.observables[name] = torch.where(
            keep, predicted[name], face.observables[name]
        )
    face.observables["velocity"] = torch.where(
        broadcast_spatial_mask(keep, predicted["velocity"]),
        predicted["velocity"],
        face.observables["velocity"],
    )
    return bad

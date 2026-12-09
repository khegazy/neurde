# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The state a face pass starts from: the interface ``(u, T)`` seed of the corrector.

The face starts from the adjacent cells of the step. The seed is the cell average of
[@Kallikounis2024, Eqs. 98-99], or a MUSCL or Roe interface state. The corrector takes the
observables of the sampled bar populations as the state of the face
([@Kallikounis2022, Sec. III B 3]). A face whose sampled state is non-physical keeps the seed.

The file is separate because the seed is the start of the pass. ``FacePass`` calls it once
before the corrector, and the run's ``seed`` selects the rule here.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING

import torch

from neurde.config.finite_volume_policy_models import (
    FacePredictorTemperatureAverage,
    PcSeed,
)
from neurde.fields import Fields
from neurde.solver.finite_volume.transport.dugks.face_stencil import (
    FacePassStencil,
    face_node_fields,
)
from neurde.utils.layout import pin_velocity_components

if TYPE_CHECKING:
    from neurde.config.finite_volume_policy_models import DugksTransportConfig
    from neurde.context.numeric import Numeric
    from neurde.solver.finite_volume.populations.frames import FrameMap
    from neurde.solver.finite_volume.populations.kinetics import Kinetics

Tensor = torch.Tensor


def average_temperature_face_state(
    numeric: Numeric,
    T_L: Tensor,
    T_R: Tensor,
    *,
    mode: FacePredictorTemperatureAverage,
) -> Tensor:
    """
    Average the temperature at an interface, linearly or through ``sqrt(T)``.

    Args:
        numeric: Numeric of the run. Its floor clamps the result.
        T_L: Temperature of the cell below the interface.
        T_R: Temperature of the cell above the interface.
        mode: ``"linear"`` averages ``T``. Any other mode averages ``sqrt(T)`` and squares
            the mean.

    Returns:
        The temperature at the interface.
    """
    if mode == "linear":
        return numeric.clamp_floor(0.5 * (T_L + T_R))
    sqrtT_L = torch.sqrt(numeric.clamp_floor(T_L))
    sqrtT_R = torch.sqrt(numeric.clamp_floor(T_R))
    sqrtT_face = 0.5 * (sqrtT_L + sqrtT_R)
    return numeric.clamp_floor(sqrtT_face**2)


def muscl_interface_scalar(
    v_m1: Tensor,
    v_L: Tensor,
    v_R: Tensor,
    v_p2: Tensor,
    *,
    spacing: float,
    limiter_fn: Callable[[Tensor, Tensor], Tensor],
) -> Tensor:
    """
    Reconstruct the MUSCL interface value between the ``L`` and ``R`` cells.

    The MUSCL seed uses it for each component of ``u`` and for ``sqrt(T)``.

    Args:
        v_m1: Value in the cell below ``L``.
        v_L: Value in the cell below the interface.
        v_R: Value in the cell above the interface.
        v_p2: Value in the cell above ``R``.
        spacing: Cell size along the normal.
        limiter_fn: Slope limiter. It maps the backward and forward differences to one
            slope difference.

    Returns:
        The mean of the two face values that the left and right slopes give.
    """
    half_dx = 0.5 * spacing
    slope_L = limiter_fn(v_L - v_m1, v_R - v_L) / spacing
    slope_R = limiter_fn(v_R - v_L, v_p2 - v_R) / spacing
    v_L_face = v_L + half_dx * slope_L
    v_R_face = v_R - half_dx * slope_R
    return 0.5 * (v_L_face + v_R_face)


def muscl_face_predictor(
    stencil: FacePassStencil,
    *,
    spacing: float,
    limiter_fn: Callable[[Tensor, Tensor], Tensor],
    floor: float,
    pinned_components: Sequence[int] = (),
) -> tuple[Tensor, Tensor]:
    """
    Bootstrap the DUGKS face from a normal stencil with an Eq. 47-type MUSCL.

    The function reconstructs ``u`` component-wise and ``T`` through a ``sqrt(T)`` MUSCL,
    then squares. ``pinned_components`` zeroes the lattice channels with no spatial axis
    (1D-on-D2Q16 convention).

    Args:
        stencil: Normal strip with its nearest halos on either side for MUSCL.
        spacing: Cell size along the face normal.
        limiter_fn: MUSCL limiter, for example the ``limit`` of the solver
            ``reconstruction``.
        floor: Lower bound of the temperature.
        pinned_components: Lattice channels with no spatial axis. The function zeroes
            them in the velocity.

    Returns:
        The face velocity ``u`` and the face temperature ``T``.
    """
    halos_l, halos_r = stencil.require_normal_halos()
    halo_l, halo_r = halos_l[0], halos_r[0]
    left = stencil.left.cell
    right = stencil.right.cell
    sqrtT_m1 = torch.sqrt(torch.clamp(halo_l.observables["temperature"], min=floor))
    sqrtT_L = torch.sqrt(torch.clamp(left.observables["temperature"], min=floor))
    sqrtT_R = torch.sqrt(torch.clamp(right.observables["temperature"], min=floor))
    sqrtT_p2 = torch.sqrt(torch.clamp(halo_r.observables["temperature"], min=floor))

    u_face = muscl_interface_scalar(
        halo_l.observables["velocity"],
        left.observables["velocity"],
        right.observables["velocity"],
        halo_r.observables["velocity"],
        spacing=spacing,
        limiter_fn=limiter_fn,
    )
    sqrtT_face = muscl_interface_scalar(
        sqrtT_m1,
        sqrtT_L,
        sqrtT_R,
        sqrtT_p2,
        spacing=spacing,
        limiter_fn=limiter_fn,
    )
    u_face = pin_velocity_components(u_face, pinned_components)
    T_face = torch.clamp(sqrtT_face**2, min=floor)
    return u_face, T_face


def roe_face_predictor(
    left: Fields,
    right: Fields,
    *,
    mass_observable: str,
    heat_capacity: float,
    floor: float,
) -> tuple[Tensor, Tensor]:
    """
    Compute the Roe-weighted interface state (``pc_seed == "roe"``).

    Args:
        left: Cell node below the interface, with the *mass_observable*, ``velocity`` and
            ``temperature`` observables.
        right: Cell node above the interface, with the same observables.
        mass_observable: Name of the mass observable.
        heat_capacity: The ``Cv`` of the solver, for an ideal gas.
        floor: Lower bound of the density weights and of the temperature.

    Returns:
        The face velocity ``u`` and the face temperature ``T``.
    """
    rho0, u0, T0 = (
        left.observables[mass_observable],
        left.observables["velocity"],
        left.observables["temperature"],
    )
    rho1, u1, T1 = (
        right.observables[mass_observable],
        right.observables["velocity"],
        right.observables["temperature"],
    )

    sqrt0 = torch.sqrt(torch.clamp(rho0, min=floor))
    sqrt1 = torch.sqrt(torch.clamp(rho1, min=floor))
    denom = torch.clamp(sqrt0 + sqrt1, min=floor)
    vc = 1
    u_face = (sqrt0 * u0 + sqrt1 * u1) / denom
    speed0_sq = torch.sum(u0 * u0, dim=vc)
    speed1_sq = torch.sum(u1 * u1, dim=vc)
    speed_face_sq = torch.sum(u_face * u_face, dim=vc)
    H0 = (heat_capacity + 1.0) * T0 + 0.5 * speed0_sq
    H1 = (heat_capacity + 1.0) * T1 + 0.5 * speed1_sq
    H_face = (sqrt0 * H0 + sqrt1 * H1) / denom
    T_face = (H_face - 0.5 * speed_face_sq) / (heat_capacity + 1.0)
    return u_face, torch.clamp(T_face, min=floor)


def face_predictor_seed(
    stencil: FacePassStencil,
    *,
    method: PcSeed,
    numeric: Numeric,
    spacing: float | None = None,
    limiter_fn: Callable[[Tensor, Tensor], Tensor] | None = None,
    heat_capacity: float | None = None,
    mass_observable: str | None = None,
    pinned_components: Sequence[int] = (),
    temperature_average: FacePredictorTemperatureAverage,
) -> tuple[Tensor, Tensor]:
    """
    Dispatch the interface ``(u, T)`` seed for the DUGKS face predictor.

    Methods:
        ``"average"``: arithmetic mean of the primitives of the adjacent cells. ``T`` uses
            ``temperature_average``.
        ``"muscl"``: MUSCL over the full normal stencil (of the type of [@Kallikounis2022, Eq. 47]). It requires the
            normal halos of ``stencil`` plus ``spacing`` and ``limiter_fn``. It is the
            default PC seed when ``reconstruction.muscl`` is enabled.
        ``"roe"``: density-weighted Roe average (``pc_seed``). It requires
            ``heat_capacity`` (= ``Cv``) and ``mass_observable``.

    Args:
        stencil: Stencil of the face.
        method: Seed method.
        numeric: Numeric of the run. Its floor bounds the seed.
        spacing: Cell size along the normal. Required for ``"muscl"``.
        limiter_fn: Slope limiter. Required for ``"muscl"``.
        heat_capacity: The ``Cv`` of the solver. Required for ``"roe"``.
        mass_observable: Name of the mass observable. Required for ``"roe"``.
        pinned_components: Lattice channels with no spatial axis. The function zeroes them
            in the velocity.
        temperature_average: Averaging mode for ``"average"``.

    Returns:
        The face velocity ``u`` and the face temperature ``T``.

    Raises:
        ValueError: If ``"roe"`` lacks ``heat_capacity`` or ``mass_observable``, if ``"muscl"``
            lacks ``spacing`` or ``limiter_fn``, or if ``method`` is unknown.
    """
    left, right = stencil.left.cell, stencil.right.cell
    if method == "average":
        u_face = 0.5 * (left.observables["velocity"] + right.observables["velocity"])
        T_face = average_temperature_face_state(
            numeric,
            left.observables["temperature"],
            right.observables["temperature"],
            mode=temperature_average,
        )
        u_face = pin_velocity_components(u_face, pinned_components)
        return u_face, T_face

    if method == "roe":
        if heat_capacity is None or mass_observable is None:
            raise ValueError(
                "roe face predictor requires heat_capacity (= Cv) and the mass."
            )
        return roe_face_predictor(
            left,
            right,
            mass_observable=mass_observable,
            heat_capacity=heat_capacity,
            floor=numeric.floor,
        )

    if method == "muscl":
        if spacing is None or limiter_fn is None:
            raise ValueError("muscl face predictor requires spacing and limiter_fn.")
        return muscl_face_predictor(
            stencil,
            spacing=spacing,
            limiter_fn=limiter_fn,
            floor=numeric.floor,
            pinned_components=pinned_components,
        )

    raise ValueError(f"Unknown face predictor method {method!r}")


def initial_face_predictor(
    stencil: FacePassStencil,
    spacing: float,
    *,
    config: DugksTransportConfig,
    numeric: Numeric,
    kinetics: Kinetics,
    frames: FrameMap,
    limit: Callable[[Tensor, Tensor], Tensor],
) -> tuple[Tensor, Tensor]:
    """
    Compute the ``(u, T)`` that a face pass starts its frame from.

    The run's seed selects the rule (:func:`face_predictor_seed`).

    Args:
        stencil: Stencil of the face.
        spacing: Cell size along the face normal.
        config: The DUGKS transport policy. ``seed`` selects the rule.
        numeric: Numeric of the run.
        kinetics: Kinetics of the run. It gives ``Cv`` and the mass observable.
        frames: Frame map. It gives the pinned velocity components.
        limit: Slope limiter.

    Returns:
        The face velocity ``u`` and the face temperature ``T``.
    """
    method = config.seed
    average = config.face_pc.temperature_average
    pinned = frames.pinned_velocity_components
    match method:
        case "average":
            return face_predictor_seed(
                stencil,
                method=method,
                numeric=numeric,
                temperature_average=average,
                pinned_components=pinned,
            )
        case "muscl":
            return face_predictor_seed(
                stencil,
                method=method,
                numeric=numeric,
                spacing=spacing,
                limiter_fn=limit,
                temperature_average=average,
                pinned_components=pinned,
            )
        case "roe":
            return face_predictor_seed(
                stencil,
                method=method,
                numeric=numeric,
                heat_capacity=kinetics.Cv,
                mass_observable=kinetics.populations.mass_observable,
                temperature_average=average,
                pinned_components=pinned,
            )


def initial_face(
    st: FacePassStencil,
    spacing: float,
    *,
    config: DugksTransportConfig,
    numeric: Numeric,
    kinetics: Kinetics,
    frames: FrameMap,
    limit: Callable[[Tensor, Tensor], Tensor],
) -> Fields:
    """
    Build the face before its first sample.

    The face holds the observables of the cell-average frame (:func:`initial_face_predictor`)
    and the mean of the populations and the density of its two cells. The function acts on
    tensors, so it compiles.

    Args:
        st: Stencil of the face.
        spacing: Cell size along the face normal.
        config: The DUGKS transport policy.
        numeric: Numeric of the run.
        kinetics: Kinetics of the run.
        frames: Frame map.
        limit: Slope limiter.

    Returns:
        The face state.
    """
    left, right = st.left.cell, st.right.cell
    u_face, T_face = initial_face_predictor(
        st,
        spacing,
        config=config,
        numeric=numeric,
        kinetics=kinetics,
        frames=frames,
        limit=limit,
    )
    return face_node_fields(
        dists={
            label: 0.5 * (left.dists[label] + right.dists[label])
            for label in kinetics.populations.labels
        },
        observables={
            kinetics.populations.mass_observable: 0.5
            * (
                left.observables[kinetics.populations.mass_observable]
                + right.observables[kinetics.populations.mass_observable]
            ),
            "velocity": u_face,
            "temperature": T_face,
        },
    )

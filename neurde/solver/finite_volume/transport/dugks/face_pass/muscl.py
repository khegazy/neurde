# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The MUSCL half-step sample of the bar populations at an interface.

The sample follows [@Kallikounis2022, Eqs. 47-48]. The populations of the two cells around the face, seen from the frame of the
face, are reconstructed along the normal and along each tangent. The reconstruction is the
profile of the cell
(:class:`~neurde.solver.finite_volume.reconstruction.profile.Profile`) of the run's
:class:`~neurde.solver.finite_volume.reconstruction.schemes.Reconstruction`. That is a limited slope
as in the paper, or a high-order scheme that reads more cells. The functions read the
profile at the departure point (:func:`normal_muscl_sides`, :func:`tangent_muscl_sides`).
The upwind side per node is the bar sample of the face (:func:`sample_bar`).

The file is separate because ``FacePass._sample_face`` is its only caller. The corrector
does not import it.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import TYPE_CHECKING

import torch

from neurde.solver.finite_volume.transport.discontinuities import along_populations
from neurde.solver.finite_volume.transport.dugks.face_axis import FaceAxis
from neurde.solver.finite_volume.transport.dugks.face_force import upwind_side
from neurde.solver.finite_volume.transport.dugks.face_pass.forcing import (
    apply_characteristic_face_force,
)
from neurde.solver.finite_volume.transport.dugks.face_pass.stencil import (
    SidePops,
    StencilPops,
    stencil_pops,
)
from neurde.solver.finite_volume.transport.dugks.face_stencil import FacePassStencil

if TYPE_CHECKING:
    from neurde.fields import Fields
    from neurde.kinetic.contracts import NodeFrame
    from neurde.solver.finite_volume.populations.frames import FrameMap, Moments
    from neurde.solver.finite_volume.populations.kinetics import Kinetics
    from neurde.solver.finite_volume.reconstruction.schemes import Reconstruction
    from neurde.solver.finite_volume.transport.dugks.face_pass.context import (
        FacePassContext,
    )

Tensor = torch.Tensor


def tangent_muscl_correction(
    cells: Sequence[Tensor],
    v_face: Tensor,
    face: FaceAxis,
    *,
    half_dt: float | Tensor,
    reconstruction: Reconstruction,
    flag: Tensor | None = None,
) -> Tensor:
    """
    Compute the vectorized tangential MUSCL correction for the DUGKS half step.

    The formula is [@Kallikounis2022, Eq. 47]. ``face.tangent_axes`` and
    ``face.tangent_spacings`` select the tangent directions.
    ``Nt == 0`` gives an exact zero correction. The correction is the profile of the cell,
    at the foot of the characteristic in cell widths, less the average.

    Args:
        cells: Averages of the ``2 radius + 1`` cells along the tangent, the own cell of the
            face in the middle. Each has shape ``(..., Nt)`` with the stacked tangent
            directions on the last axis.
        v_face: Velocity of the nodes, shape ``(B, Q, D, *face_spatial)``.
        face: Face axis. It selects the tangent axes and gives their spacings.
        half_dt: Half of the step length, ``dt / 2``.
        reconstruction: Reconstruction of the run. Its ``radius`` locates the middle cell.
        flag: Along which tangent axes the cell holds a discontinuity, shape
            ``(B, 1, ..., Nt)``. Only a reconstruction that steps in discontinuities reads it.

    Returns:
        The correction summed over the tangent axes, shape of a cell without its last axis.

    Raises:
        ValueError: If a cell has no trailing axis of length ``Nt``, or if a tangent axis is
            out of range for ``v_face``.
    """
    components = tuple(face.tangent_axes)
    n_t = len(components)
    centre = cells[reconstruction.radius]
    if any(cell.shape[-1:] != (n_t,) for cell in cells):
        raise ValueError(
            "the cells must have a trailing axis of length "
            f"len(face.tangent_axes)={n_t}; got "
            f"{[tuple(cell.shape[-1:]) for cell in cells]}"
        )
    if not components:
        return centre.new_zeros(centre.shape[:-1])

    n_components = v_face.shape[2]
    if min(components) < 0 or max(components) >= n_components:
        raise ValueError(
            f"face.tangent_axes {components} out of range for v_face with "
            f"{n_components} velocity components"
        )
    spacing = torch.as_tensor(
        face.tangent_spacings, dtype=centre.dtype, device=centre.device
    )
    v_tangent = torch.stack(
        [v_face[:, :, component, ...] for component in components], dim=-1
    )
    foot = -half_dt * v_tangent / spacing
    profile = reconstruction.flagged_profile(
        cells, None if flag is None else along_populations(flag, centre)
    )
    return (profile.at(foot) - centre).sum(dim=-1)


def normal_muscl_correction(
    cells: Sequence[Tensor],
    v_face: Tensor,
    face: FaceAxis,
    *,
    half_dt: float | Tensor,
    departure_sign: float,
    reconstruction: Reconstruction,
    flag: Tensor | None = None,
) -> Tensor:
    """
    Compute the normal-direction MUSCL half-step correction [@Kallikounis2022, Eq. 47].

    The function uses ``face.normal_axis`` and ``face.spacing``. The correction is the
    profile of the donor, at the departure point in cell widths from its centre, less its
    average.

    Args:
        cells: Averages of the ``2 radius + 1`` cells along the normal, the donor cell in
            the middle.
        v_face: Velocity of the nodes, shape ``(B, Q, D, *face_spatial)``.
        face: Face axis.
        half_dt: Half of the step length, ``dt / 2``.
        departure_sign: ``+1`` for the high (forward) face or ``-1`` for the low face.
        reconstruction: Reconstruction of the run. Its ``radius`` locates the donor.
        flag: Whether the donor holds a discontinuity, shape ``(B, 1, ...)``. Only a
            reconstruction that steps in discontinuities reads it.

    Returns:
        The correction of the donor, in the shape of the profile at the foot.

    Raises:
        ValueError: If ``departure_sign`` is not ``+1`` or ``-1``, or if the normal axis is
            out of range for ``v_face``.
    """
    spacing = face.spacing
    normal_component = face.normal_axis
    if departure_sign not in (1.0, -1.0):
        raise ValueError(f"departure_sign must be +1 or -1; got {departure_sign!r}")
    n_components = v_face.shape[2]
    if not 0 <= normal_component < n_components:
        raise ValueError(
            f"face.normal_component {normal_component} out of range for v_face with "
            f"{n_components} velocity components"
        )
    foot = (
        0.5 * departure_sign - half_dt * v_face[:, :, normal_component, ...] / spacing
    )
    centre = cells[reconstruction.radius]
    profile = reconstruction.flagged_profile(
        cells, None if flag is None else along_populations(flag, centre)
    )
    return profile.at(foot) - centre


def slope_support_mask(
    nodes: tuple[Fields, ...], frame: NodeFrame, kinetics: Kinetics
) -> dict[str, Tensor]:
    """
    Mark, per population, the faces whose stencil nodes all lie in the velocity support.

    The support is that of *frame*. A node lies inside it when
    ``|u_node - u_frame| <= c_max sqrt(T)`` on each axis. Here ``c_max`` is the widest
    abscissa of the Grad lattice of the population.

    A Grad transform matches moments. It represents a state only where the discrete
    velocities of the destination frame can carry the bulk velocity of that state. A stencil
    cell outside the support transforms to populations with no relation to its state. Such a
    cell lies on the far side of a contact or a rarefaction fan from the face. A MUSCL slope
    through those populations is a slope through noise. The reconstruction on those faces is
    the centre value. The paper gives this role to its slope limiter. The support bound is
    what the velocity set itself can represent.

    Args:
        nodes: Stencil nodes whose velocities are tested.
        frame: Frame of the face.
        kinetics: Kinetics that gives the populations and their Grad lattices.

    Returns:
        A boolean mask per population label, shape ``(B, 1, *faces)``.
    """
    du = [(node.observables["velocity"] - frame.velocity).abs() for node in nodes]
    width = torch.sqrt(frame.temperature)
    masks: dict[str, Tensor] = {}
    for population in kinetics.populations.populations:
        abscissae = kinetics.lattice_for(population.grad_contract).grad_abscissae
        support = width * abscissae.abs().amax(dim=0).to(width).view(
            1, -1, *([1] * (width.ndim - 2))
        )
        inside = torch.ones_like(width, dtype=torch.bool)
        for delta in du:
            inside = inside & (delta <= support).all(dim=1, keepdim=True)
        masks[population.label] = inside
    return masks


def normal_muscl_sides(
    ctx: FacePassContext,
    st: FacePassStencil,
    frame_face: NodeFrame,
    velocities: Mapping[str, Tensor],
    pops: StencilPops,
    *,
    kinetics: Kinetics,
    reconstruction: Reconstruction,
) -> tuple[dict[str, Tensor], dict[str, Tensor]]:
    """
    Correct the centre populations of the two sides with the normal MUSCL half step.

    Each donor is reconstructed from the ``2 radius + 1`` cells around it.

    Args:
        ctx: Inputs of the pass.
        st: Stencil of the face.
        frame_face: Frame of the face.
        velocities: Node velocities by population label, shape ``(B, Q, D, *faces)``.
        pops: Populations of the stencil in the frame of the face.
        kinetics: Kinetics of the run.
        reconstruction: Reconstruction of the run.

    Returns:
        The corrected populations of the left and of the right side, each by label.
    """
    half_dt = 0.5 * ctx.step_dt
    radius = reconstruction.radius
    halos_l, halos_r = st.require_normal_halos()
    assert len(halos_l) >= radius and len(halos_r) >= radius
    behind, ahead = halos_l[:radius][::-1], halos_r[:radius]
    # the window of the left donor ends one cell short of the far halo, the right one's
    # starts one cell later
    nodes0 = (*behind, st.left.cell, st.right.cell, *ahead[: radius - 1])
    nodes1 = (*behind[1:], st.left.cell, st.right.cell, *ahead)
    pops_behind = pops.halos_left[:radius][::-1]
    pops_ahead = pops.halos_right[:radius]
    states0 = (*pops_behind, pops.left.cell, pops.right.cell, *pops_ahead[: radius - 1])
    states1 = (*pops_behind[1:], pops.left.cell, pops.right.cell, *pops_ahead)
    sloped0 = slope_support_mask(nodes0, frame_face, kinetics)
    sloped1 = slope_support_mask(nodes1, frame_face, kinetics)

    def corrected(
        states: Sequence[Mapping[str, Tensor]],
        centre: Mapping[str, Tensor],
        sloped: Mapping[str, Tensor],
        departure_sign: float,
        flag: Tensor | None,
    ) -> dict[str, Tensor]:
        return {
            label: centre[label]
            + normal_muscl_correction(
                [state[label] for state in states],
                velocities[label],
                ctx.face,
                half_dt=half_dt,
                departure_sign=departure_sign,
                reconstruction=reconstruction,
                flag=flag,
            ).where(sloped[label], 0.0)
            for label in centre
        }

    flags = st.flags
    return (
        corrected(
            states0,
            pops.left.cell,
            sloped0,
            1.0,
            None if flags is None else flags.left_normal,
        ),
        corrected(
            states1,
            pops.right.cell,
            sloped1,
            -1.0,
            None if flags is None else flags.right_normal,
        ),
    )


def tangent_muscl_sides(
    ctx: FacePassContext,
    st: FacePassStencil,
    frame_face: NodeFrame,
    velocities: Mapping[str, Tensor],
    pops: StencilPops,
    sides: tuple[dict[str, Tensor], dict[str, Tensor]],
    *,
    kinetics: Kinetics,
    reconstruction: Reconstruction,
) -> tuple[dict[str, Tensor], dict[str, Tensor]]:
    """
    Add the tangent MUSCL correction of the two sides to the normally corrected *sides*.

    Args:
        ctx: Inputs of the pass.
        st: Stencil of the face.
        frame_face: Frame of the face.
        velocities: Node velocities by population label, shape ``(B, Q, D, *faces)``.
        pops: Populations of the stencil in the frame of the face.
        sides: The left and the right populations after the normal correction, each by
            label.
        kinetics: Kinetics of the run.
        reconstruction: Reconstruction of the run.

    Returns:
        The left and the right populations with the tangent correction added, each by label.

    Raises:
        RuntimeError: If the tangent count of the stencil differs from the tangent axes of
            the face.
    """
    labels = kinetics.populations.labels
    half_dt = 0.5 * ctx.step_dt
    radius = reconstruction.radius
    left_tm, left_tp, right_tm, right_tp = st.require_tangent_nodes()
    tangent_axes = tuple(ctx.face.tangent_axes)
    if st.n_tangent != len(tangent_axes):
        raise RuntimeError(
            f"stencil Nt={st.n_tangent} != face tangent_axes={tangent_axes}"
        )

    def corrected(
        side: Mapping[str, Tensor],
        of: SidePops,
        cell: Fields,
        minus_nodes: tuple[tuple[Fields, ...], ...],
        plus_nodes: tuple[tuple[Fields, ...], ...],
        flags: tuple[Tensor, ...] | None,
    ) -> dict[str, Tensor]:
        # the window along each tangent axis, the stacked axes last: the states at
        # distance ``radius .. 1`` before the cell, the cell, then ``1 .. radius`` after
        def window(label: str) -> list[Tensor]:
            def stacked(per_axis: Sequence[Mapping[str, Tensor]]) -> Tensor:
                return torch.stack([state[label] for state in per_axis], dim=-1)

            return [
                *(
                    stacked([axis[d] for axis in of.tangent_minus])
                    for d in range(radius - 1, -1, -1)
                ),
                stacked([of.cell] * len(of.tangent_minus)),
                *(
                    stacked([axis[d] for axis in of.tangent_plus])
                    for d in range(radius)
                ),
            ]

        sloped = slope_support_mask(
            (
                cell,
                *(node for axis in minus_nodes for node in axis[:radius]),
                *(node for axis in plus_nodes for node in axis[:radius]),
            ),
            frame_face,
            kinetics,
        )
        return {
            label: side[label]
            + tangent_muscl_correction(
                window(label),
                velocities[label],
                ctx.face,
                half_dt=half_dt,
                reconstruction=reconstruction,
                flag=None if flags is None else torch.stack(flags, dim=-1),
            ).where(sloped[label], 0.0)
            for label in labels
        }

    side0, side1 = sides
    flags = st.flags
    return (
        corrected(
            side0,
            pops.left,
            st.left.cell,
            left_tm,
            left_tp,
            None if flags is None else flags.left_tangent,
        ),
        corrected(
            side1,
            pops.right,
            st.right.cell,
            right_tm,
            right_tp,
            None if flags is None else flags.right_tangent,
        ),
    )


def sample_bar(
    ctx: FacePassContext,
    st: FacePassStencil,
    face: Fields,
    moments: Mapping[str, Moments],
    *,
    kinetics: Kinetics,
    frames: FrameMap,
    reconstruction: Reconstruction,
    limit: Callable[[Tensor, Tensor], Tensor],
) -> None:
    """
    Sample the bar populations in the frame of the face with one MUSCL half step.

    The sample is the departure-point sample and the interface bar populations
    [@Kallikounis2022, Eqs. 47-48]. The function writes it into ``face.dists``, one population per population of
    the model.

    Args:
        ctx: Inputs of the pass.
        st: Stencil of the face.
        face: Face state. Its ``observables`` give the frame, and the function writes
            ``dists`` in place.
        moments: The stacked moments of each population of the stencil, by label
            (:meth:`~neurde.solver.finite_volume.populations.frames.FrameMap.stencil_moments`).
        kinetics: Kinetics of the run.
        frames: Frame map.
        reconstruction: Reconstruction of the run.
        limit: Slope limiter of the characteristic force.
    """
    config = ctx.config
    vc = ctx.face.normal_axis
    half_dt = 0.5 * ctx.step_dt
    labels = kinetics.populations.labels
    frame_face = kinetics.frame_of(
        face.observables["velocity"],
        face.observables["temperature"],
        floor=config.floor,
    )
    v = kinetics.population_velocities(frame_face.velocity, frame_face.temperature)
    v_normal = {label: v[label][:, :, vc] for label in labels}
    pops = stencil_pops(ctx, frame_face, moments, frames=frames)
    side0, side1 = pops.left.cell, pops.right.cell

    use_muscl = ctx.use_muscl and st.has_normal_muscl()
    if use_muscl:
        sides = normal_muscl_sides(
            ctx,
            st,
            frame_face,
            v,
            pops,
            kinetics=kinetics,
            reconstruction=reconstruction,
        )
        if (
            len(ctx.face.tangent_axes) > 0
            and ctx.face.tangent_spacings
            and st.has_tangent_muscl()
        ):
            sides = tangent_muscl_sides(
                ctx,
                st,
                frame_face,
                v,
                pops,
                sides,
                kinetics=kinetics,
                reconstruction=reconstruction,
            )
        side0, side1 = sides

    bar = {
        label: upwind_side(v_normal[label], side0[label], side1[label])
        for label in labels
    }
    bar = apply_characteristic_face_force(
        bar,
        face=ctx.face,
        step_dt=ctx.step_dt,
        force_sf=ctx.force_sf,
        force_sg=ctx.force_sg,
        force_tau=ctx.force_tau,
        v_normal=v_normal,
        velocities=v,
        half_dt=half_dt,
        use_muscl=use_muscl,
        limit=limit,
        kinetics=kinetics,
    )
    for label, population in bar.items():
        face.dists[label] = population

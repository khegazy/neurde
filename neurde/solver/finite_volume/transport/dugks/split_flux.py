# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Kinetic flux-vector splitting on each cell's own velocity set.

The update serves a face whose sampled state has no physical moments. The high-order
sample of such a face can leave no density or no internal energy, so the face takes the
flux of the two cells beside it instead.

The flux of such a pair is split [@Pullin1980; @Deshpande1986; @Mandal1994]. Each cell keeps
its populations on its own nodes. It contributes the half-range sum of those that cross the
face (:func:`split_face_flux`). Both sides get the same numbers, so the update conserves
mass, momentum and energy. The update is first order: it uses the cell-centre populations and
no slope.

The file is separate because it works on plain populations and observables, with a frame
map, and imports nothing of the face pass. ``face_pass/split_flux.py`` adapts the stencil to
it, and tests call it directly.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from neurde.solver.finite_volume.populations.frames import FrameMap

Tensor = torch.Tensor


@dataclass(frozen=True)
class SplitSide:
    """
    One side of a face: the populations of a cell and the observables of their frame.

    Args:
        dists: Populations of the cell by label, shape ``(B, Q, *spatial)``.
        velocity: Velocity of the frame, shape ``(B, D, *spatial)``.
        temperature: Temperature of the frame, shape ``(B, 1, *spatial)``.
    """

    dists: Mapping[str, Tensor]
    velocity: Tensor
    temperature: Tensor


def split_face_flux(
    frames: FrameMap,
    left: SplitSide,
    right: SplitSide,
    *,
    axis: int,
    floor: float,
) -> tuple[dict[str, Tensor], dict[str, Tensor]]:
    """
    Compute the flux across a face along *axis*, between the cells *left* and *right*.

    The flux comes as populations on each side. It carries every raw moment ``phi`` that the
    Grad contract of a population preserves. For order 3 these are
    ``1, v_a, v_a v_b, v_a v_b v_c``. The flux of ``phi`` is the half-range sum

        F[phi] = sum_{v^L_n > 0} v^L_n phi(v^L_i) f^L_i
               + sum_{v^R_n < 0} v^R_n phi(v^R_i) f^R_i,

    over the own nodes of each side, ``v^L`` and ``v^R``
    (:meth:`~neurde.solver.finite_volume.populations.kinetics.Kinetics.population_velocities` in its
    frame). Here ``n`` is the *axis*.

    This is the equilibrium flux method [@Pullin1980] as the flux-vector splitting
    [@Deshpande1986; @Mandal1994]. The function takes it on the non-equilibrium populations
    that the cells carry, as is done for the Chapman-Enskog distribution [@Chou1997]. The moments of ``v_n f``, ``v_n v_n f`` and
    ``v_n (|v|^2/2 f + g)`` are among them. So ``F`` holds the mass, momentum and energy fluxes. A node with ``v_n = 0``
    carries no flux and enters neither sum.

    ``F`` is one set of numbers for both cells. The function hands it to each side as the
    populations on the own nodes of that side whose raw moments through the order of the
    contract are ``F``. That is the rebuild half of the Grad transform in the frame of the
    cell
    (:func:`~neurde.kinetic.polynomials.hermite.grad.populations_from_raw_moments`). The
    moments of the lifted fluxes on each side are then the same half-range sums, and the flux
    is conservative. No cell is ever transformed into the frame of the other. Both cells
    share the nodes of the lattice, and the half-range sums are already a population on them.
    The function makes no lift.

    Args:
        frames: Frame map of the run. It lifts the flux onto the nodes of each cell, and it
            holds the kinetics.
        left: The cell on the low side of the face.
        right: The cell on the high side of the face.
        axis: Spatial axis of the face normal.
        floor: Lower bound of the temperature of a frame.

    Returns:
        The fluxes on the own nodes of the left cell and of the right cell, each by label.
    """
    kinetics = frames.kinetics
    cell_frames = tuple(
        kinetics.frame_of(side.velocity, side.temperature, floor=floor)
        for side in (left, right)
    )
    nodes = tuple(
        kinetics.population_velocities(frame.velocity, frame.temperature)
        for frame in cell_frames
    )
    fluxes: tuple[dict[str, Tensor], dict[str, Tensor]] = ({}, {})
    for population in kinetics.populations.populations:
        label = population.label
        v_left, v_right = (side[label] for side in nodes)
        vn_left, vn_right = v_left[:, :, axis], v_right[:, :, axis]
        # A vector population (a momentum, a field) has its components before the nodes,
        # and each is a scalar population of its own on the same nodes.
        vector = left.dists[label].ndim > vn_left.ndim
        components = range(left.dists[label].shape[1]) if vector else (None,)
        lifted: tuple[list[Tensor], list[Tensor]] = ([], [])
        for component in components:
            f_left, f_right = (
                (
                    side.dists[label]
                    if component is None
                    else side.dists[label][:, component]
                )
                for side in (left, right)
            )
            outgoing = torch.where(vn_left > 0, vn_left * f_left, 0.0)
            incoming = torch.where(vn_right < 0, vn_right * f_right, 0.0)
            low, high = frames.lift_flux(
                outgoing,
                incoming,
                (v_left, v_right),
                (cell_frames[0], cell_frames[1]),
                grad_contract=population.grad_contract,
            )
            lifted[0].append(low)
            lifted[1].append(high)
        for side in (0, 1):
            fluxes[side][label] = (
                torch.stack(lifted[side], dim=1) if vector else lifted[side][0]
            )
    return fluxes

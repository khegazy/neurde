# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
r"""
The finite-difference solution of the constant-density Kelvin-Voigt wave equation.

This is the "FDM" that an LBM paper compares its acoustic physics with
[@Xia2022, Eqs. 33-36]. It serves media that have no exact field. It
is separate from `layered`, which has the exact field for layers, solves every frequency
in closed form and steps nothing in time.

The unknown is the total stress ``P = c^2 rho' + eta rho'_t``. ``P`` is the quantity
that is continuous across an interface, as in the exact reference. For a mass-rate
source ``q`` with the density ``rho0`` constant, it obeys

.. math::

    P_{tt} = c^2 \nabla^2 P + \eta \nabla^2 P_t + w (\dot Q + \tau_r \ddot Q), \qquad
    \tau_r = \eta / c^2,

because ``rho'_tt = lap P + w q'`` and ``P = (c^2 + eta d_t) rho'``. ``w`` is the weight
of the emitter, which carries the ``c^2`` of its layer as in `layered`. The pressure
that the lattice physics records is ``p = c^2 rho'``. It follows from
``tau_r p_t + p = P`` and is integrated alongside, exactly for a ``P`` that is linear
over a step.

The step is leapfrog in time and five-point in space, with the viscous term lagged by
one step. `stable_substeps` sets the step from ``a + 2 b <= 4``, with
``a = h^2 c^2 k^2`` and ``b = h eta k^2``. This is the stability condition of
``z^2 - (2 - a - b) z + 1 - b = 0`` at the largest ``k^2 = 8 / dx^2``. The dispersion is
that of any second-order scheme: about 2 % in the peak of the field at 46 cells per
wavelength. The edges are zero walls, preceded by an optional quadratic sponge of
*sponge* cells. The sponge damps ``P`` at its outer edge at the rate ``3 E c / (W dx)``.
Here ``W`` is *sponge*. ``E`` is *sponge_e_folds*, the e-folds of amplitude across the
layer.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import torch
from torch import Tensor

from neurde.reference.acoustic.layered import Emitter
from neurde.utils.tensor import dtype_tiny

STABILITY_MARGIN = 2.0
"""
The bound that ``a + 2 b`` is held below, half the limit of 4.

See the module docstring.
"""

SPONGE_RAMP_POWER = 2
"""
The exponent of the damping ramp of the sponge.

The damping rate falls to zero from the outer edge as ``((W - d) / W)^2``.
"""


@dataclass(frozen=True)
class FdtdField:
    """
    The fields of `fdtd` at its frames, each ``(frames, depth, lateral)``.

    Args:
        stress: The stress ``P = p + tau_r p_t``, continuous across an interface.
        pressure: The pressure ``p = c^2 rho'``, as the lattice physics records it.
    """

    stress: Tensor

    pressure: Tensor


def stable_substeps(
    sound_speed: Tensor, viscosity: Tensor, *, dx: float, dt: float
) -> int:
    """
    Return the fewest substeps per *dt* that keep the step stable.

    The leapfrog step is stable with the margin `STABILITY_MARGIN`.

    Args:
        sound_speed: The sound speed ``c`` of each node, shape ``(depth, lateral)``.
        viscosity: The longitudinal viscosity ``eta`` of each node, with the same shape.
        dx: The node spacing.
        dt: The time per step.

    Returns:
        The number of substeps, at least 1.
    """
    k_squared = 8.0 / dx**2
    c_squared = sound_speed.max().item() ** 2
    cost = (c_squared * dt**2 + 2.0 * dt * viscosity.max().item()) * k_squared
    return max(1, math.ceil(cost / STABILITY_MARGIN))


def laplacian(field: Tensor, dx: float) -> Tensor:
    """
    Apply the five-point Laplacian over the last two axes.

    Args:
        field: The field, shape ``(..., depth, lateral)``.
        dx: The node spacing.

    Returns:
        The Laplacian, with the shape of *field*. It is zero on the outermost nodes.
    """
    lap = torch.zeros_like(field)
    lap[..., 1:-1, 1:-1] = (
        field[..., 2:, 1:-1]
        + field[..., :-2, 1:-1]
        + field[..., 1:-1, 2:]
        + field[..., 1:-1, :-2]
        - 4.0 * field[..., 1:-1, 1:-1]
    ) / dx**2
    return lap


def fdtd(
    sound_speed: Tensor,
    viscosity: Tensor,
    emitter: Emitter,
    *,
    steps: int,
    frame_steps: Sequence[int],
    dt: float = 1.0,
    dx: float = 1.0,
    substeps: int | None = None,
    sponge: int = 0,
    sponge_e_folds: float = 10.0,
    device: torch.device | str = "cpu",
) -> FdtdField:
    """
    Solve the stress and pressure of a monopole in a viscous medium.

    The medium has the sound speed ``c`` and the viscosity ``eta``, both of shape
    ``(depth, lateral)``. `LayeredHalfSpace.rasterize` gives them for layers. The
    function records a frame at ``t = step dt`` for each of *frame_steps*.

    The emitter is the one of the exact reference, so its weights include the ``c^2`` of
    its layer. Autograd differentiates its waveform ``Q`` to give ``Q'`` and ``Q''`` for
    the source. Its nodes are at integer positions. The substeps divide *dt*. A *sponge*
    of that many cells absorbs at the edges, with *sponge_e_folds* e-folds of amplitude
    across it. The fields are in double precision.

    Args:
        sound_speed: The sound speed ``c``, shape ``(depth, lateral)``.
        viscosity: The longitudinal viscosity ``eta``, with the same shape.
        emitter: The monopole source.
        steps: The number of steps to advance.
        frame_steps: The steps at which to record a frame, each in ``[0, steps]``.
        dt: The time per step.
        dx: The node spacing.
        substeps: The substeps per *dt*. ``None`` uses `stable_substeps`.
        sponge: The width of the absorbing layer at the edges, in cells. 0 turns it off.
        sponge_e_folds: The e-folds of amplitude across the sponge.
        device: The device to compute on.

    Returns:
        The stress and the pressure, one frame for each of *frame_steps*.

    Raises:
        ValueError: If the emitter is not a monopole, if its nodes are not at integer
            positions, or if a frame step is outside ``[0, steps]``.
    """
    if emitter.kind != "monopole":
        raise ValueError("the finite-difference solver drives a monopole")
    if not (
        torch.equal(emitter.depth, emitter.depth.round())
        and torch.equal(emitter.lateral, emitter.lateral.round())
    ):
        raise ValueError("the emitter's nodes must be at integer positions")
    device = torch.device(device)
    speed = sound_speed.to(device=device, dtype=torch.float64)
    eta = viscosity.to(device=device, dtype=torch.float64)
    n_sub = substeps or stable_substeps(speed, eta, dx=dx, dt=dt)
    h = dt / n_sub
    relaxation = eta / speed**2

    nodes = (
        emitter.depth.to(device).round().long(),
        emitter.lateral.to(device).round().long(),
    )
    weight = emitter.weight.to(device=device, dtype=torch.float64)
    node_relaxation = relaxation[nodes]

    times = torch.arange(steps * n_sub, dtype=torch.float64, device=device) * h
    times.requires_grad_(True)
    rate = torch.autograd.grad(emitter.waveform(times).sum(), times, create_graph=True)[
        0
    ]
    rate_2 = torch.autograd.grad(rate.sum(), times)[0]
    rate = rate.detach()

    damping = torch.ones_like(speed)
    if sponge:
        rows, columns = torch.meshgrid(
            *(torch.arange(n, device=device, dtype=torch.float64) for n in speed.shape),
            indexing="ij",
        )
        edge = torch.minimum(
            torch.minimum(rows, speed.shape[0] - 1 - rows),
            torch.minimum(columns, speed.shape[1] - 1 - columns),
        )
        ramp = ((sponge - edge) / sponge).clamp(0.0, 1.0) ** SPONGE_RAMP_POWER
        damping = torch.exp(
            -(SPONGE_RAMP_POWER + 1.0)
            * sponge_e_folds
            * speed
            / (sponge * dx)
            * ramp
            * h
        )

    decay = torch.where(
        relaxation > 0.0,
        torch.exp(-h / relaxation.clamp_min(dtype_tiny(relaxation))),
        torch.zeros_like(relaxation),
    )
    stress_before = torch.zeros_like(speed)
    stress = torch.zeros_like(speed)
    pressure = torch.zeros_like(speed)
    wanted = {step * n_sub: i for i, step in enumerate(frame_steps)}
    slots: list[tuple[Tensor, Tensor] | None] = [None] * len(frame_steps)

    for m in range(steps * n_sub + 1):
        if m in wanted:
            slots[wanted[m]] = (stress.clone(), pressure.clone())
        if m == steps * n_sub:
            break
        lap = laplacian(torch.stack([stress, (stress - stress_before) / h]), dx)
        acceleration = speed**2 * lap[0] + eta * lap[1]
        acceleration.index_put_(
            nodes, weight * (rate[m] + node_relaxation * rate_2[m]), accumulate=True
        )
        following = 2.0 * stress - stress_before + h**2 * acceleration
        following[0, :] = following[-1, :] = 0.0
        following[:, 0] = following[:, -1] = 0.0
        stress_before, stress = stress * damping, following * damping
        slope = (stress - stress_before) / h
        pressure = (
            stress
            - slope * relaxation
            + (pressure - stress_before + slope * relaxation) * decay
        )
    frames = [slot for slot in slots if slot is not None]
    if len(frames) != len(frame_steps):
        raise ValueError(
            f"frame_steps must lie in [0, {steps}], got {list(frame_steps)}"
        )
    return FdtdField(
        torch.stack([frame[0] for frame in frames]),
        torch.stack([frame[1] for frame in frames]),
    )

# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Ricker-driven Gaussian monopoles for the exact acoustic reference.

`simulations/acoustic/reference.py` and the tests import this module. It is separate
from `layered` (`neurde.reference.acoustic.layered`), which solves any emitter and knows
no source law.

A multipole source law of a physics (`neurde.forcing.laws.multipole`) injects
``amplitude * exp(-ln2 r^2 / w^2) * gain(t)`` with no cutoff. `gaussian_monopole` is the
same profile, truncated at *reach* cells. Its tail past six widths is below ``1e-11``.
`ricker` reproduces the ``ricker`` track that the ``drive.gain`` of a case names
(`neurde.config.track_library.ricker`), vectorized over a tensor of times. It is the
``Q(t)`` that the `~neurde.reference.acoustic.layered.Emitter.waveform` of a monopole
wants. A case that gives no ``delay`` peaks at ``1.5 / frequency``, the default of the
track (``periods = 1.5``).
"""

from __future__ import annotations

import math
from collections.abc import Callable

import torch

from neurde.reference.acoustic.layered import Emitter, Layer

Waveform = Callable[[torch.Tensor], torch.Tensor]


def ricker(frequency: float, periods: float = 2.5) -> tuple[Waveform, Waveform]:
    """
    Build a Ricker wavelet and its time derivative.

    The wavelet has the peak frequency *frequency* and peaks *periods* periods in, at
    ``delay = periods / frequency``. The default delay of ``2.5 / f`` leaves ``Q(0)``
    below ``1e-18``. The delay of the track, ``1.5 / f``, starts from about ``-1e-8``.
    Both functions are zero before ``t = 0``.

    Args:
        frequency: The peak frequency, in cycles per step.
        periods: The time of the peak, in periods of *frequency*.

    Returns:
        ``(Q, dQ/dt)``, each a function of a tensor of times.
    """
    a = (math.pi * frequency) ** 2
    delay = periods / frequency

    def wavelet(t: torch.Tensor) -> torch.Tensor:
        tau = t - delay
        return torch.where(
            t >= 0, (1 - 2 * a * tau**2) * torch.exp(-a * tau**2), torch.zeros_like(t)
        )

    def rate(t: torch.Tensor) -> torch.Tensor:
        tau = t - delay
        return torch.where(
            t >= 0,
            torch.exp(-a * tau**2) * (4 * a**2 * tau**3 - 6 * a * tau),
            torch.zeros_like(t),
        )

    return wavelet, rate


def ricker_integral(frequency: float, periods: float = 2.5) -> Waveform:
    """
    Build the time integral of the Ricker wavelet.

    The integral of the wavelet of `ricker` is ``s exp(-a s^2)``, with
    ``s = t - delay``. It is zero before ``t = 0``, where the wavelet has not started:
    ``1e-18``.

    Args:
        frequency: The peak frequency, in cycles per step.
        periods: The time of the peak, in periods of *frequency*.

    Returns:
        The integral, a function of a tensor of times.
    """
    a = (math.pi * frequency) ** 2
    delay = periods / frequency

    def integral(t: torch.Tensor) -> torch.Tensor:
        tau = t - delay
        return torch.where(t >= 0, tau * torch.exp(-a * tau**2), torch.zeros_like(t))

    return integral


RECORD_OFFSET = 1.0
"""
The time between a record of a rollout and a receiver of the exact reference.

Record ``i`` of a rollout is the field after ``i + 1`` steps, at time ``i + 1``. The
receivers of the exact reference are at time ``i``. A source advanced by this much
(``shift = -RECORD_OFFSET``) lets the two be compared at one clock.
"""


def gaussian_monopole(
    center: float,
    waveform: Waveform,
    *,
    amplitude: float,
    width: float,
    reach: int = 8,
    lateral: float | None = None,
    layer: Layer | None = None,
) -> Emitter:
    """
    Build the nodes of the Gaussian monopole source of a physics.

    The profile is ``exp(-ln 2 r^2 / w^2)`` times *amplitude*, out to *reach* cells. It
    is centred at depth *center* and lateral position *lateral*, which is *center* by
    default. The source is the mass-density rate of the physics. Given the *layer* that
    holds the source, the weights carry the ``c^2`` of that layer. The reference drives
    its pressure with ``c^2 q'``, so the field comes out as the pressure ``c^2 rho'``
    that the physics records, in any layer. Without a layer, the field is the density
    perturbation of a medium of unit ``c^2``.

    Args:
        center: The depth of the center, in cells.
        waveform: The time dependence ``q(t)``, on a tensor of times.
        amplitude: The factor on the profile.
        width: The width ``w`` of the profile, in cells. The profile halves at
            ``r = w``.
        reach: The half-size of the square of nodes, in cells. There are ``2 reach + 1``
            nodes along each axis.
        lateral: The lateral position of the center, in cells. ``None`` uses *center*.
        layer: The layer that holds the source. ``None`` leaves ``c^2`` out of the
            weights.

    Returns:
        The monopole `Emitter` with ``(2 reach + 1)^2`` nodes.
    """
    stiffness = 1.0 if layer is None else layer.sound_speed**2
    lateral = center if lateral is None else lateral
    offsets = torch.arange(-reach, reach + 1, dtype=torch.float64)
    x, y = torch.meshgrid(offsets, offsets, indexing="ij")
    return Emitter(
        depth=(center + x).flatten(),
        lateral=(lateral + y).flatten(),
        weight=(
            stiffness * amplitude * torch.exp(-math.log(2.0) * (x**2 + y**2) / width**2)
        ).flatten(),
        waveform=waveform,
    )


def viscous_monopole(
    center: float,
    frequency: float,
    *,
    amplitude: float,
    width: float,
    layer: Layer,
    reach: int = 8,
    lateral: float | None = None,
    shift: float = -RECORD_OFFSET,
    pressure: bool = True,
    dx: float = 1.0,
    periods: float = 2.5,
) -> list[Emitter]:
    """
    Build the emitters of a Ricker monopole as the BGK scheme delivers it.

    The BGK scheme injects mass into a Navier-Stokes fluid. This drives a Kelvin-Voigt
    layer of longitudinal viscosity ``eta`` by ``q' + eta k^2 q``. The mass rate of the
    continuity equation is also what the viscous stress of the momentum equation acts on
    [@Viggen2013a, Eqs. 22-24]. The drive of the reference,
    `gaussian_monopole`, is ``q'``. The second term is a source of weight
    ``-eta lap w``, driven by the integral of the wavelet. On shell it is a delay of
    ``eta / c^2 = 2 (tau - 1/2)`` steps.

    *shift* delays the waveform. The default compares a record with the reference at its
    own time (`RECORD_OFFSET`). Without *pressure*, the field is the density
    perturbation, not ``c^2`` times it. The nodes are cells, and *width* is in cells.
    *frequency*, *shift* and the layer use the units of a clock and a length, and a cell
    is *dx* long. The defaults are steps and cells. So the Laplacian of the profile is
    divided by ``dx^2``. The wavelet peaks *periods* periods in (`ricker`).

    Args:
        center: The depth of the center, in cells.
        frequency: The peak frequency of the wavelet, in cycles per unit of the clock.
        amplitude: The factor on the profile.
        width: The width ``w`` of the profile, in cells.
        layer: The layer that holds the source. Its ``c^2`` and its longitudinal
            viscosity set the weights.
        reach: The half-size of the square of nodes, in cells.
        lateral: The lateral position of the center, in cells. ``None`` uses *center*.
        shift: The delay of the waveform, in units of the clock.
        pressure: If true, the weights carry ``c^2`` and the field is the pressure.
        dx: The length of a cell, in the length units of the layer.
        periods: The time of the peak, in periods of *frequency*.

    Returns:
        Two emitters on the same nodes: the Gaussian monopole and the viscous term.
    """
    wavelet, _ = ricker(frequency, periods)
    integral = ricker_integral(frequency, periods)
    base = gaussian_monopole(
        center,
        lambda t: wavelet(t - shift),
        amplitude=amplitude,
        width=width,
        reach=reach,
        lateral=lateral,
        layer=layer if pressure else None,
    )
    a = math.log(2.0) / width**2
    r_squared = (base.depth - center) ** 2 + (
        base.lateral - (center if lateral is None else lateral)
    ) ** 2
    laplacian = (4.0 * a**2 * r_squared - 4.0 * a) * base.weight / dx**2
    return [
        base,
        Emitter(
            depth=base.depth,
            lateral=base.lateral,
            weight=-layer.longitudinal_viscosity * laplacian,
            waveform=lambda t: integral(t - shift),
        ),
    ]

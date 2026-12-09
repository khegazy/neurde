# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
r"""
The exact acoustic field of point sources in a layered half-space.

The finite-difference solver (`neurde.reference.acoustic.fdtd`), the sources
(`neurde.reference.acoustic.sources`), ``simulations/acoustic/reference.py`` and the
tests import this module. It is separate from `fdtd`, which steps in time. This module
solves every frequency in closed form and steps nothing.

The medium is unbounded sideways and bounded along one axis, the *depth*. Along it lie
an optional reflecting wall, a top layer that holds the sources, and an optional plane
interface over an infinite bottom layer. For every angular frequency :math:`\omega` and
lateral wavenumber :math:`k_x`, the problem along the depth is solved in closed form.
Every wall-interface reverberation is summed as a geometric series. The field is the
inverse transform over :math:`k_x` and :math:`\omega`. Nothing is stepped in space or
time, so there is no grid dispersion, no boundary reflection and no periodic image to
hide. This is the reflectivity method of seismology for a scalar acoustic medium.

The field :math:`p` solves, in a medium of density :math:`\rho(z)`, sound speed
:math:`c(z)` and longitudinal viscosity :math:`\eta(z)`,

.. math::

    p_{tt} - c^2 \rho\, \nabla\cdot(\rho^{-1} \nabla p)
        - \eta \rho\, \nabla\cdot(\rho^{-1} \nabla p_t) = S.

This is the Kelvin-Voigt model that BGK relaxation recovers (:meth:`Layer.relaxing`). At
a frequency :math:`\omega` it is the acoustic problem with the complex squared speed
:math:`c_\mathrm{eff}^2 = c^2 - i \omega \eta`. The total stress :math:`P =
c_\mathrm{eff}^2 \rho'` is continuous across an interface, and so is the normal velocity
:math:`\rho^{-1} \partial_z P`. The field that the module returns is :math:`p = c^2
\rho'` of each layer, the pressure that a lattice physics reports. The two differ by
:math:`g = c_\mathrm{eff}^2 / c^2 = 1 - i \omega \eta / c^2`. The factor :math:`g` is
the same on both sides of an interface exactly when the layers share a quality factor.
With :math:`\eta = 0` the medium is lossless and :math:`p = P`.

For an emitter of node weights :math:`w_n` at :math:`\mathbf{x}_n`, the source is

.. math::

    S = \Delta x^2 \sum_n w_n\, \delta(\mathbf{x} - \mathbf{x}_n)
        \times \begin{cases} \dot q(t) & \text{monopole} \\
        -\mathbf{d}\cdot\nabla\, q(t) & \text{dipole.} \end{cases}

A lattice source adds ``w_n q(t)`` per node and step. So ``w_n`` is the source field at
the node, the Gaussian profile times its amplitude. The node stands for a cell of area
:math:`\Delta x^2`. In a homogeneous medium :math:`p` is the density perturbation of the
acoustic LBM, :math:`\partial_{tt}\rho - c_s^2\nabla^2\rho = \partial_t q - \nabla\cdot
F`. Where the medium changes, a mass-rate source acts on the pressure as :math:`c^2 \dot
q`. Put the factor in ``weight``.

A frequency is complex, :math:`\omega + i\epsilon`, with :math:`\epsilon =
\ln(1/\mathrm{tol}) / T`. This removes the periodicity of the discrete time transform,
and the field is multiplied back by :math:`e^{\epsilon t}`. The lateral transform is
periodic too. Its period is at least the span plus :math:`c_{\max} T`, so that no image
of a source arrives within the run. A period given explicitly makes the sources periodic
instead. Then a row of emitters across it gives a plane wave, exactly.

References:
- [@Fuchs1971; @Kennett1983]: the reflectivity method.
- [@Xia2022, Eqs. 33-36]: the Kelvin-Voigt model of BGK relaxation.
- [@Xiao2025, Eq. 21]: the density perturbation of the acoustic LBM.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Literal

import torch
from scipy.fft import next_fast_len
from torch import Tensor

LATERAL_PERIOD_MARGIN = 8
"""
The cells added to the lateral period to keep source images out of the run.

The period is a count of FFT points. The margin keeps the last cell of the span off the
wrap.
"""


@dataclass(frozen=True)
class Layer:
    """
    A uniform fluid.

    Args:
        sound_speed: The speed of sound ``c``. Must be positive.
        density: The density ``rho``. Must be positive.
        longitudinal_viscosity: ``eta`` of the Kelvin-Voigt law
            ``p_tt = c^2 lap p + eta lap p_t``, in the units of ``c^2`` times a time.
            The quality factor at ``omega`` is ``c^2 / (omega eta)``. Must not be
            negative. The default is 0, a lossless layer.

    Raises:
        ValueError: If the sound speed or the density is not positive, or if the
            viscosity is negative.

    Examples:
        >>> from neurde.api.reference import Layer
        >>> Layer(sound_speed=0.5, density=1.0).longitudinal_viscosity
        0.0

        A BGK lattice of relaxation time ``tau`` is a layer with the viscosity
        ``2 c^2 (tau - 1/2) dt``:

        >>> round(Layer.relaxing(0.5, 1.0, tau=0.6).longitudinal_viscosity, 9)
        0.05
        >>> Layer(sound_speed=-1.0, density=1.0)
        Traceback (most recent call last):
            ...
        ValueError: a layer's sound speed and density must be positive, got -1 and 1
    """

    sound_speed: float
    density: float
    longitudinal_viscosity: float = 0.0

    def __post_init__(self) -> None:
        if self.sound_speed <= 0.0 or self.density <= 0.0:
            raise ValueError(
                "a layer's sound speed and density must be positive, got "
                f"{self.sound_speed:.6g} and {self.density:.6g}"
            )
        if self.longitudinal_viscosity < 0.0:
            raise ValueError(
                "a layer's viscosity cannot be negative, got "
                f"{self.longitudinal_viscosity:.6g}"
            )

    @classmethod
    def relaxing(
        cls, sound_speed: float, density: float, tau: float, dt: float = 1.0
    ) -> Layer:
        """
        Build the layer that a BGK lattice of relaxation time *tau* represents.

        The layer has the longitudinal viscosity ``eta = 2 nu = 2 c^2 (tau - 1/2) dt``
        [@Xia2022, Eqs. 33-36]. So
        ``Q = c^2 / (omega eta) = 1 / (4 pi f_m dt (tau - 1/2))`` whatever ``c`` is,
        with ``omega = 2 pi f_m``.

        Args:
            sound_speed: The speed of sound ``c``.
            density: The density ``rho``.
            tau: The dimensionless relaxation time, at least 1/2.
            dt: The time per step.

        Returns:
            The layer.

        Raises:
            ValueError: If ``tau`` is below 1/2, which is a negative viscosity. The
                message gives ``tau`` to six significant digits.
        """
        if tau < 0.5:
            raise ValueError(
                f"a relaxing layer needs tau of at least 1/2 (a negative viscosity "
                f"otherwise), got tau = {tau:.6g}"
            )
        return cls(sound_speed, density, 2.0 * sound_speed**2 * (tau - 0.5) * dt)

    @property
    def impedance(self) -> float:
        """The acoustic impedance ``rho c``."""
        return self.density * self.sound_speed


@dataclass(frozen=True)
class Interface:
    """
    The plane that separates the top layer from the bottom one below it.

    Args:
        depth: The position of the plane, in cells. The nodes at a smaller depth are in
            the top layer.
        bottom: The layer below the plane.
    """

    depth: float
    bottom: Layer


@dataclass(frozen=True)
class Wall:
    """
    A plane above the top layer that reflects pressure with a fixed coefficient.

    Args:
        depth: The position of the plane, in cells. The field exists at greater depths
            only.
        reflection: The pressure reflection coefficient, at most 1 in magnitude. ``+1``
            is a rigid wall and ``-1`` is a free surface (``p = 0``).

    Raises:
        ValueError: If the magnitude of the reflection coefficient exceeds 1.
    """

    depth: float
    reflection: float

    def __post_init__(self) -> None:
        if abs(self.reflection) > 1.0:
            raise ValueError(
                f"a wall reflects at most all of a wave, got {self.reflection:.6g}"
            )


@dataclass(frozen=True)
class LayeredHalfSpace:
    """
    A wall (optional), the top layer, an interface (optional) and the bottom layer.

    Depth increases away from the wall. The interface is deeper than every source and
    the wall is shallower than every node.

    Args:
        top: The layer that holds the sources.
        interface: The plane between the top layer and the bottom layer. ``None`` means
            the top layer is the whole medium.
        wall: The reflecting plane above the top layer. ``None`` means there is no wall.

    Raises:
        ValueError: If the interface is not deeper than the wall.
    """

    top: Layer
    interface: Interface | None = None
    wall: Wall | None = None

    def __post_init__(self) -> None:
        if (
            self.interface is not None
            and self.wall is not None
            and self.interface.depth <= self.wall.depth
        ):
            raise ValueError(
                f"the interface at depth {self.interface.depth:.6g} is not deeper than "
                f"the wall at depth {self.wall.depth:.6g}"
            )

    @property
    def fastest(self) -> float:
        """The largest sound speed in the medium."""
        if self.interface is None:
            return self.top.sound_speed
        return max(self.top.sound_speed, self.interface.bottom.sound_speed)

    def rasterize(self, shape: tuple[int, int]) -> tuple[Tensor, Tensor]:
        """
        Sample the sound speed and the viscosity of the medium on a grid.

        A node deeper than the interface is in the bottom layer, as the exact field
        reads it. A grid has no wall.

        Args:
            shape: The grid size ``(depth, lateral)``, in nodes.

        Returns:
            ``(sound_speed, viscosity)``, each of shape ``(depth, lateral)`` and in
            double precision.

        Raises:
            ValueError: If the medium has a wall.
        """
        if self.wall is not None:
            raise ValueError("a grid has no wall: rasterize the medium without it")
        depth = torch.arange(shape[0], dtype=torch.float64)[:, None]
        bottom = self.top if self.interface is None else self.interface.bottom
        in_bottom = (
            torch.zeros_like(depth, dtype=torch.long)
            if self.interface is None
            else (depth > self.interface.depth).long()
        )

        def over_the_grid(in_top_layer: float, in_bottom_layer: float) -> Tensor:
            values = torch.tensor([in_top_layer, in_bottom_layer], dtype=torch.float64)
            return values[in_bottom].expand(shape).contiguous()

        return (
            over_the_grid(self.top.sound_speed, bottom.sound_speed),
            over_the_grid(
                self.top.longitudinal_viscosity, bottom.longitudinal_viscosity
            ),
        )


@dataclass(frozen=True)
class Emitter:
    """
    The nodes of one source and what drives them.

    A monopole adds ``waveform(t)`` as a mass rate. A dipole applies it as a force along
    ``direction``.

    Args:
        depth: The node positions along the depth, in cells, shape ``(n,)``.
        lateral: The node positions along the other axis, in cells, shape ``(n,)``.
        weight: The source field at each node (its profile times its amplitude), shape
            ``(n,)``.
        waveform: The time dependence ``q(t)``, on a tensor of times. It is zero before
            ``t = 0``.
        kind: ``monopole`` or ``dipole``.
        direction: The unit vector ``(depth, lateral)`` of the force of a dipole. A
            monopole ignores it.

    Raises:
        ValueError: If ``depth``, ``lateral`` and ``weight`` differ in shape, or if a
            dipole has no direction.
    """

    depth: Tensor
    lateral: Tensor
    weight: Tensor
    waveform: Callable[[Tensor], Tensor]
    kind: Literal["monopole", "dipole"] = "monopole"
    direction: tuple[float, float] = (0.0, 0.0)

    def __post_init__(self) -> None:
        if not self.depth.shape == self.lateral.shape == self.weight.shape:
            raise ValueError("an emitter's depth, lateral and weight differ in shape")
        if self.kind == "dipole" and math.hypot(*self.direction) == 0.0:
            raise ValueError("a dipole needs a direction")


@dataclass(frozen=True)
class Field:
    """
    The pressure ``p``, as ``solve`` recorded it.

    Args:
        wavefields: The pressure at ``t = step dt`` for each of the ``frame_steps``,
            shape ``(frames, depth, lateral)``.
        receivers: The pressure at the receivers at ``t = 0, dt, ..., (steps - 1) dt``,
            shape ``(steps, receivers)``.
    """

    wavefields: Tensor
    receivers: Tensor


def normal_incidence_coefficients(top: Layer, bottom: Layer) -> tuple[float, float]:
    """
    Compute the coefficients of a plane wave that meets an interface head on.

    The coefficients are the pressure reflected and transmitted per unit incident. With
    ``Z = rho c``, they are ``R = (Z_b - Z_t) / (Z_b + Z_t)`` and ``T = 1 + R``.

    Args:
        top: The layer that the wave comes from.
        bottom: The layer beyond the interface.

    Returns:
        ``(R, T)``.
    """
    reflection = (bottom.impedance - top.impedance) / (bottom.impedance + top.impedance)
    return reflection, 1.0 + reflection


def squared_speed(omega: complex, layer: Layer) -> complex:
    """
    Compute the squared speed of a Kelvin-Voigt layer at *omega*.

    The squared speed is ``c^2 - i omega eta``.

    Args:
        omega: The angular frequency, real or complex.
        layer: The layer.

    Returns:
        The complex squared speed.
    """
    return layer.sound_speed**2 - 1j * omega * layer.longitudinal_viscosity


def vertical_wavenumber(omega: complex, layer: Layer, kx: Tensor) -> Tensor:
    """
    Compute the vertical wavenumber of a layer.

    ``k_z = sqrt(omega^2 / (c^2 - i omega eta) - k_x^2)``, on the branch whose waves
    leave the source or decay: ``Im k_z >= 0``.

    Args:
        omega: The angular frequency, real or complex.
        layer: The layer.
        kx: The lateral wavenumbers.

    Returns:
        ``k_z``, a complex tensor with the shape of *kx*.
    """
    kz = torch.sqrt(
        omega**2 / squared_speed(omega, layer) - kx.to(torch.complex128) ** 2
    )
    return torch.where(kz.imag < 0, -kz, kz)


def interface_reflection(
    top: Layer, bottom: Layer, kz_top: Tensor, kz_bottom: Tensor
) -> Tensor:
    """
    Compute the pressure reflection coefficient of an interface.

    The coefficient is for a plane wave of vertical wavenumbers *kz_top* and
    *kz_bottom*. Continuity of ``p`` and of ``rho^-1 dp/dz`` gives
    ``(rho_b k_t - rho_t k_b) / (rho_b k_t + rho_t k_b)``.

    Args:
        top: The layer above the interface.
        bottom: The layer below the interface.
        kz_top: The vertical wavenumber in the top layer.
        kz_bottom: The vertical wavenumber in the bottom layer.

    Returns:
        The coefficient, a complex tensor with the shape of the wavenumbers.
    """
    return (bottom.density * kz_top - top.density * kz_bottom) / (
        bottom.density * kz_top + top.density * kz_bottom
    )


def solve(
    medium: LayeredHalfSpace,
    emitters: Sequence[Emitter],
    *,
    shape: tuple[int, int],
    dx: float,
    dt: float,
    steps: int,
    frame_steps: Sequence[int] = (),
    receivers: Sequence[tuple[int, int]] = (),
    lateral_period: int | None = None,
    time_pad_factor: float = 4.0,
    damping_tol: float = 1.0e-6,
    spectral_tol: float = 1.0e-10,
    device: torch.device | str = "cpu",
) -> Field:
    """
    Compute the exact pressure of emitters in a layered half-space.

    The pressure is on a ``shape = (depth, lateral)`` grid of nodes ``dx`` apart, at
    ``steps`` times ``dt`` apart. The nodes are at integer depth and lateral positions,
    in cells. Every source must lie in the top layer and below the wall. The wall must
    not be below node 0. The lateral period must not be shorter than the grid. The
    function records the wavefields at *frame_steps* and the receivers, given as node
    indices, at every step.

    *lateral_period*, in cells, makes everything periodic along the lateral axis. The
    default is the shortest period, of an efficient FFT length, in which no image of a
    source arrives within the run. *time_pad_factor* and *damping_tol* set the time
    period of ``time_pad_factor * steps`` samples and the residual of the
    complex-frequency damping at its end. *spectral_tol* drops the frequencies whose
    emitted spectrum is below it, relative to the largest.

    Args:
        medium: The layered half-space.
        emitters: The sources.
        shape: The grid size ``(depth, lateral)``, in nodes.
        dx: The node spacing.
        dt: The time per step.
        steps: The number of time steps to record.
        frame_steps: The steps at which to record the wavefields.
        receivers: The ``(depth, lateral)`` node indices to record at every step.
        lateral_period: The lateral period, in cells. ``None`` chooses the shortest
            period that keeps the images of the sources out of the run.
        time_pad_factor: The ratio of the number of time samples to *steps*.
        damping_tol: The residual of the complex-frequency damping at the end of the
            time period.
        spectral_tol: The cutoff of the emitted spectrum, relative to its largest value.
        device: The device to compute on.

    Returns:
        The wavefields ``(frames, depth, lateral)`` and the receiver series
        ``(steps, receivers)``.

    Raises:
        ValueError: If one of these conditions fails.

    Examples:
        A Ricker monopole in a lossless fluid with a receiver 32 cells away. The wavelet
        peaks 50 steps in, and the sound takes 32 / 0.5 = 64 steps to cross the gap. So
        the record is zero until about step 90, and its largest value is near step 114:

        >>> from neurde.api.reference import Layer, LayeredHalfSpace, solve
        >>> from neurde.api.reference import viscous_monopole
        >>> layer = Layer(sound_speed=0.5, density=1.0)
        >>> emitters = viscous_monopole(16, 0.05, amplitude=1.0, width=2.0, layer=layer)
        >>> field = solve(
        ...     LayeredHalfSpace(layer),
        ...     emitters,
        ...     shape=(32, 64),
        ...     dx=1.0,
        ...     dt=1.0,
        ...     steps=160,
        ...     receivers=[(16, 48)],
        ... )
        >>> tuple(field.receivers.shape)
        (160, 1)
        >>> pressure = field.receivers[:, 0].abs()
        >>> 105 < int(pressure.argmax()) < 120
        True
        >>> bool(pressure[:80].max() < 1e-5 * pressure.max())
        True
    """
    n_depth, n_lateral = shape
    device = torch.device(device)
    top = medium.top
    interface = medium.interface
    wall = medium.wall
    for emitter in emitters:
        if interface is not None and bool((emitter.depth >= interface.depth).any()):
            raise ValueError(
                f"a source is not above the interface at depth {interface.depth:.6g}"
            )
        if wall is not None and bool((emitter.depth < wall.depth).any()):
            raise ValueError(f"a source is above the wall at depth {wall.depth:.6g}")
    if wall is not None and wall.depth > 0:
        raise ValueError(
            f"the grid must lie below the wall: its depth is {wall.depth:.6g}, node 0 is above it"
        )

    n_time = int(next_fast_len(math.ceil(time_pad_factor * steps)))
    period = n_time * dt
    damping = math.log(1.0 / damping_tol) / period
    times = torch.arange(n_time, dtype=torch.float64, device=device) * dt
    omega = (
        2.0
        * math.pi
        * torch.arange(n_time // 2 + 1, dtype=torch.float64, device=device)
        / period
    )
    omega_c = omega + 1j * damping

    spectra = []
    for emitter in emitters:
        drive = emitter.waveform(times) * torch.exp(-damping * times)
        spectrum = torch.conj(torch.fft.fft(drive))[: omega.numel()] * dt
        spectra.append(
            -1j * omega_c * spectrum if emitter.kind == "monopole" else spectrum
        )
    stacked = torch.stack(spectra).to(torch.complex128)
    magnitude = stacked.abs().amax(dim=0)
    n_freq = int(torch.nonzero(magnitude > spectral_tol * magnitude.max()).amax()) + 1

    lateral_all = torch.cat([emitter.lateral for emitter in emitters])
    if lateral_period is None:
        span = max(n_lateral - 1, float(lateral_all.max())) - min(
            0.0, float(lateral_all.min())
        )
        reach = medium.fastest * steps * dt / dx
        n_kx = int(next_fast_len(math.ceil(span + reach) + LATERAL_PERIOD_MARGIN))
    else:
        n_kx = lateral_period
    if n_lateral > n_kx:
        raise ValueError(
            f"the lateral period of {n_kx} cells is shorter than the {n_lateral}-cell grid"
        )
    kx = (
        2.0
        * math.pi
        * torch.fft.fftfreq(n_kx, d=dx, dtype=torch.float64, device=device)
    )
    kx_c = kx.to(torch.complex128)

    # One lateral spectrum per (emitter, depth): the nodes of a row share their depth.
    rows: list[tuple[int, float, Tensor]] = []
    for index, emitter in enumerate(emitters):
        for row_depth in torch.unique(emitter.depth):
            chosen = emitter.depth == row_depth
            lateral = emitter.lateral[chosen].to(device=device, dtype=torch.float64)
            weight = emitter.weight[chosen].to(device=device, dtype=torch.complex128)
            phase = torch.exp(-1j * kx_c[None, :] * (lateral * dx)[:, None])
            rows.append((index, float(row_depth), (weight[:, None] * phase).sum(dim=0)))

    nodes = torch.arange(n_depth, dtype=torch.float64, device=device)
    in_top = (
        nodes < interface.depth
        if interface is not None
        else torch.ones_like(nodes, dtype=torch.bool)
    )
    depth_top, depth_bottom = nodes[in_top], nodes[~in_top]

    frame_times = torch.as_tensor(
        [step * dt for step in frame_steps], dtype=torch.float64, device=device
    )
    frames = torch.zeros(
        (len(frame_steps), n_depth, n_lateral), dtype=torch.float64, device=device
    )
    receiver_index = torch.as_tensor(
        receivers, dtype=torch.long, device=device
    ).reshape(-1, 2)
    receiver_spectrum = torch.zeros(
        (n_freq, receiver_index.shape[0]), dtype=torch.complex128, device=device
    )

    for m in range(n_freq):
        w = complex(omega_c[m])
        kz_top = vertical_wavenumber(w, top, kx)
        green = 1j * dx * dx / (2.0 * kz_top * squared_speed(w, top))

        field_top = torch.zeros(
            (depth_top.numel(), n_kx), dtype=torch.complex128, device=device
        )
        up_at_wall = torch.zeros(n_kx, dtype=torch.complex128, device=device)
        down_at_interface = torch.zeros(n_kx, dtype=torch.complex128, device=device)
        for index, row_depth, lateral in rows:
            emitter = emitters[index]
            base = green * stacked[index, m] * lateral
            if emitter.kind == "monopole":
                down = up = base
            else:
                depth_dir, lateral_dir = emitter.direction
                down = -1j * (kz_top * depth_dir + kx_c * lateral_dir) * base
                up = -1j * (-kz_top * depth_dir + kx_c * lateral_dir) * base
            distance = depth_top - row_depth
            wave = torch.exp(1j * kz_top[None, :] * (distance.abs() * dx)[:, None])
            field_top += (
                (distance > 0)[:, None] * down[None, :]
                + (distance < 0)[:, None] * up[None, :]
                + (distance == 0)[:, None] * (0.5 * (down + up))[None, :]
            ) * wave
            if wall is not None:
                up_at_wall += up * torch.exp(
                    1j * kz_top * (row_depth - wall.depth) * dx
                )
            if interface is not None:
                down_at_interface += down * torch.exp(
                    1j * kz_top * (interface.depth - row_depth) * dx
                )

        if interface is None:
            if wall is not None:
                field_top += (wall.reflection * up_at_wall)[None, :] * torch.exp(
                    1j * kz_top[None, :] * ((depth_top - wall.depth) * dx)[:, None]
                )
            field_kx = field_top
        else:
            kz_bottom = vertical_wavenumber(w, interface.bottom, kx)
            reflection = interface_reflection(top, interface.bottom, kz_top, kz_bottom)
            arriving = down_at_interface
            if wall is not None:
                layer = torch.exp(1j * kz_top * (interface.depth - wall.depth) * dx)
                downward = (
                    wall.reflection
                    * (up_at_wall + reflection * layer * down_at_interface)
                    / (1.0 - wall.reflection * reflection * layer * layer)
                )
                arriving = down_at_interface + downward * layer
                field_top += downward[None, :] * torch.exp(
                    1j * kz_top[None, :] * ((depth_top - wall.depth) * dx)[:, None]
                )
            field_top += (reflection * arriving)[None, :] * torch.exp(
                1j * kz_top[None, :] * ((interface.depth - depth_top) * dx)[:, None]
            )
            # P, not p, is continuous: p = P / g in each layer.
            stress_to_pressure = (
                squared_speed(w, top)
                / top.sound_speed**2
                / (squared_speed(w, interface.bottom) / interface.bottom.sound_speed**2)
            )
            field_bottom = ((1.0 + reflection) * stress_to_pressure * arriving)[
                None, :
            ] * torch.exp(
                1j
                * kz_bottom[None, :]
                * ((depth_bottom - interface.depth) * dx)[:, None]
            )
            field_kx = torch.cat([field_top, field_bottom], dim=0)

        field = torch.fft.ifft(field_kx, dim=1)[:, :n_lateral] / dx
        weight_m = 1.0 if m == 0 else 2.0
        if len(frame_steps):
            phase_t = torch.exp(-1j * float(omega[m]) * frame_times)
            frames += weight_m * (field[None] * phase_t[:, None, None]).real
        receiver_spectrum[m] = (
            weight_m * field[receiver_index[:, 0], receiver_index[:, 1]]
        )

    frames *= (torch.exp(damping * frame_times) / period)[:, None, None]
    record_times = torch.arange(steps, dtype=torch.float64, device=device) * dt
    phase = torch.exp(-1j * record_times[:, None] * omega[None, :n_freq])
    series = (phase @ receiver_spectrum).real * (
        torch.exp(damping * record_times) / period
    )[:, None]
    return Field(wavefields=frames, receivers=series)

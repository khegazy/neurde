# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The exact and the linear waves of ideal MHD in a periodic box.

The module holds the circularly polarised Alfvén wave, exact at any amplitude, and the
linear fast, Alfvén and slow modes. The initial state of the wave cases (`simulations/compressible_mhd/initialize.py`) and the
reference overlay of the group (`simulations/compressible_mhd/reference.py`) both import this
module, so the two share one formula. It is a separate file from the Euler references because
it carries a magnetic field, and so three components of the velocity and of the field.

The state is uniform, at rest, with a field ``B_0`` that makes the angle ``theta`` with the
wave vector ``k``. The code absorbs ``mu_0`` into ``B``, so the Alfvén speed is
``B / sqrt(rho)``. A wave is a function of ``k . x - omega t`` only, where the wave vector
holds a whole number of cycles in each side of the box. The frame of the wave is ``k`` and
two directions across it, ``e1`` and ``e2``. For ``k`` in the plane of a two-dimensional
grid, ``e1`` is in the plane and ``e2`` is ``z``.

- **Circular.** ``theta = 0`` and ``B = B_0 k + b (cos phi e1 + sin phi e2)``, with
  ``u = -(b / sqrt(rho)) (cos phi e1 + sin phi e2)`` and ``phi = k . x - v_A |k| t``. The
  density, the pressure and ``|B|`` stay uniform. The pair solves the ideal equations at any
  amplitude. It needs ``e1`` and ``e2`` at once, so a two-dimensional grid needs the
  out-of-plane components.
- **Linear.** The perturbation of a mode is the right eigenvector of the one-dimensional
  system along ``k`` in the primitive variables ``(rho, u_k, u_1, u_2, B_1, B_2, p)``,
  times ``amplitude cos(phi)``. The phase speed is that of the mode. The field is at an angle
  to ``k``, because along ``k`` and across it the modes coincide.

References:
- [@Stone2008, Sec. 8.4]: the circularly polarised Alfvén wave is an exact nonlinear solution
  of ideal MHD, and a test of the dispersion of a scheme.
- [@Stone2008, Appendix]: the eigenvalues and eigenvectors of the linearised system in the
  primitive variables.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import torch
from torch import Tensor

type WaveMode = Literal["circular", "alfven", "fast", "slow"]
"""A wave of the box: the exact circular Alfvén wave, or one linear mode."""

_SIMPLE_EIGENVALUE = 1e-9
"""The relative gap that keeps an eigenvalue of the wave system apart from its
neighbours."""


def mhd_wave_speeds(
    density: float, pressure: float, field: float, gamma: float, angle: float
) -> tuple[float, float, float]:
    """
    Return the speeds of the fast, Alfvén and slow waves in a uniform plasma at rest.

    With ``c^2 = gamma p / rho``, ``a^2 = B^2 / rho`` and ``theta`` the angle between the
    wave vector and the field, the Alfvén speed is ``a |cos theta|``. The magnetosonic speeds
    are ``c_{f,s}^2 = [(c^2 + a^2) +- sqrt((c^2 + a^2)^2 - 4 c^2 a^2 cos^2 theta)] / 2``.

    Args:
        density: The density ``rho``.
        pressure: The pressure ``p``.
        field: The strength ``|B|`` of the uniform field.
        gamma: The ratio of specific heats.
        angle: The angle between the wave vector and the field, in radians.

    Returns:
        The fast, Alfvén and slow speeds, in this order. The first is the largest.
    """
    sound_sq = gamma * pressure / density
    alfven_sq = field * field / density
    along_sq = alfven_sq * math.cos(angle) ** 2
    total = sound_sq + alfven_sq
    gap = math.sqrt(max(total * total - 4.0 * sound_sq * along_sq, 0.0))
    return (
        math.sqrt(0.5 * (total + gap)),
        math.sqrt(along_sq),
        math.sqrt(max(0.5 * (total - gap), 0.0)),
    )


@dataclass(frozen=True, slots=True)
class MhdWave:
    """
    A wave of ideal MHD in a periodic box, on a uniform plasma at rest.

    Args:
        mode: The wave. ``circular`` is the exact Alfvén wave of any amplitude. The others
            are the linear modes.
        density: The density ``rho`` of the plasma.
        pressure: The pressure ``p`` of the plasma.
        field: The strength ``|B_0|`` of the uniform field.
        amplitude: The size of the wave. For ``circular`` and ``alfven`` it is the
            transverse field over ``|B_0|``. For ``fast`` and ``slow`` it is the relative
            density perturbation.
        cycles: The whole number of waves in the box along each axis. The wave vector is
            ``2 pi cycles / length``.
        angle: The angle between the field and the wave vector, in radians. It is 0 for
            ``circular`` and between 0 and ``pi / 2``, exclusive, for a linear mode.

    Raises:
        ValueError: If a state is not positive, the amplitude is not positive, a cycle count
            is 0 for every axis, or the angle does not suit the mode.
    """

    mode: WaveMode
    density: float
    pressure: float
    field: float
    amplitude: float
    cycles: tuple[int, ...]
    angle: float = 0.0

    def __post_init__(self) -> None:
        for name in ("density", "pressure", "field", "amplitude"):
            if getattr(self, name) <= 0.0:
                raise ValueError(
                    f"MhdWave {name} must be positive, got {getattr(self, name)}"
                )
        if not any(self.cycles):
            raise ValueError("MhdWave needs a wave vector: every cycle count is 0")
        if self.mode == "circular":
            if self.angle != 0.0:
                raise ValueError(
                    "the circular wave has the field along the wave vector"
                )
        elif not 0.0 < self.angle < 0.5 * math.pi:
            raise ValueError(
                f"a linear mode needs 0 < angle < pi/2, got {self.angle}: along the wave "
                "vector and across it the modes coincide"
            )

    def speed(self, gamma: float) -> float:
        """
        Return the phase speed of the wave.

        Args:
            gamma: The ratio of specific heats.

        Returns:
            The Alfvén speed ``|B_0| / sqrt(rho)`` for the circular wave, and the speed of
            the mode for a linear one.
        """
        fast, alfven, slow = mhd_wave_speeds(
            self.density, self.pressure, self.field, gamma, self.angle
        )
        return {
            "circular": self.field / math.sqrt(self.density),
            "alfven": alfven,
            "fast": fast,
            "slow": slow,
        }[self.mode]

    def signal_speed(self, gamma: float) -> float:
        """
        Return the speed that the lattice scaling of a case bounds, ``max(|u| + c_f)``.

        The speed is uniform for the circular wave: ``|u| = b / sqrt(rho)`` and
        ``c_f^2 = (gamma p + |B|^2) / rho`` with ``|B|^2 = B_0^2 + b^2``. For a linear mode
        it is ``sqrt((gamma p + B_0^2) / rho)``, which the small perturbation leaves out.

        Args:
            gamma: The ratio of specific heats.

        Returns:
            The speed, in the units of the velocity.
        """
        root = math.sqrt(self.density)
        if self.mode == "circular":
            transverse = self.amplitude * self.field
            return transverse / root + math.sqrt(
                (gamma * self.pressure + self.field**2 + transverse**2) / self.density
            )
        return math.sqrt((gamma * self.pressure + self.field**2) / self.density)

    def scaled(self, speed: float, gamma: float) -> MhdWave:
        """
        Return the wave scaled so that its ``signal_speed`` is *speed*.

        The field takes the factor and the pressure takes its square. The density does not
        change. The scaled state is the same wave, with every speed in the factor. This is
        the acoustic scaling of the compressible MHD cases at a constant CFL number.

        Args:
            speed: The ``signal_speed`` that the result has.
            gamma: The ratio of specific heats.

        Returns:
            The scaled wave.
        """
        factor = speed / self.signal_speed(gamma)
        return MhdWave(
            self.mode,
            self.density,
            self.pressure * factor**2,
            self.field * factor,
            self.amplitude,
            self.cycles,
            self.angle,
        )

    def fields(
        self,
        coordinates: Sequence[Tensor],
        *,
        lo: Sequence[float],
        length: Sequence[float],
        t: float,
        gamma: float,
    ) -> dict[str, Tensor]:
        """
        Evaluate the wave on a mesh at time *t*.

        The mesh is the product of the 1-D *coordinates*. The wave has the phase
        ``k . (x - lo) - omega t`` with ``k = 2 pi cycles / length``, so it is periodic in
        the box.

        Args:
            coordinates: The coordinates along each axis, one 1-D tensor per axis. There is
                one per entry of ``cycles``.
            lo: The lower corner of the box, one value per axis.
            length: The extent of the box along each axis.
            t: The time, in the units of the coordinates over the units of the speed.
            gamma: The ratio of specific heats.

        Returns:
            ``density`` and ``pressure``, shaped ``(*spatial)``, and ``velocity`` and
            ``magnetic_field``, shaped ``(*spatial, 3)``. The out-of-plane component of a
            grid of fewer than three axes is the last.

        Raises:
            ValueError: If there are not as many coordinates, lengths and corners as
                cycles, or the wave has more than three axes.
        """
        axes = len(self.cycles)
        if not len(coordinates) == len(lo) == len(length) == axes or axes > 3:
            raise ValueError(
                f"the wave has {axes} axes, got {len(coordinates)} coordinates, "
                f"{len(lo)} corners and {len(length)} lengths"
            )
        mesh = torch.meshgrid(*coordinates, indexing="ij")
        wavenumbers = [
            2.0 * math.pi * n / extent
            for n, extent in zip(self.cycles, length, strict=True)
        ]
        magnitude = math.sqrt(sum(k * k for k in wavenumbers))
        along = _unit([*wavenumbers, *[0.0] * (3 - axes)])
        across_1 = _unit(
            _cross((0.0, 0.0, 1.0), along)
            if along[:2] != (0.0, 0.0)
            else (1.0, 0.0, 0.0)
        )
        across_2 = _cross(along, across_1)
        speed = self.speed(gamma)
        phase = torch.full_like(mesh[0], -speed * magnitude * t)
        for k, x, corner in zip(wavenumbers, mesh, lo, strict=True):
            phase = phase + k * (x - corner)
        cos, sin = torch.cos(phase), torch.sin(phase)
        ones = torch.ones_like(phase)
        sin_angle, cos_angle = math.sin(self.angle), math.cos(self.angle)
        base_field = [
            self.field * (cos_angle * a + sin_angle * b)
            for a, b in zip(along, across_1, strict=True)
        ]
        if self.mode == "circular":
            transverse = self.amplitude * self.field
            wave = [
                transverse * (cos * c1 + sin * c2)
                for c1, c2 in zip(across_1, across_2, strict=True)
            ]
            velocity = [-w / math.sqrt(self.density) for w in wave]
            field = [b * ones + w for b, w in zip(base_field, wave, strict=True)]
            density, pressure = self.density * ones, self.pressure * ones
        else:
            eigenvector = self._eigenvector(gamma)
            reference = self.density if self.mode in ("fast", "slow") else self.field
            index = 0 if self.mode in ("fast", "slow") else 5
            scale = self.amplitude * reference / eigenvector[index] * cos
            rho, u_n, u_1, u_2, b_1, b_2, p = (float(c) * scale for c in eigenvector)
            velocity = [
                u_n * a + u_1 * b + u_2 * c
                for a, b, c in zip(along, across_1, across_2, strict=True)
            ]
            field = [
                base * ones + b_1 * b + b_2 * c
                for base, b, c in zip(base_field, across_1, across_2, strict=True)
            ]
            density, pressure = self.density * ones + rho, self.pressure * ones + p
        return {
            "density": density,
            "pressure": pressure,
            "velocity": torch.stack(velocity, dim=-1),
            "magnetic_field": torch.stack(field, dim=-1),
        }

    def _eigenvector(self, gamma: float) -> list[float]:
        """
        Return the right eigenvector of the mode in the primitive variables.

        The variables are ``(rho, u_k, u_1, u_2, B_1, B_2, p)``. The one-dimensional system about the plasma at rest, linearised, is
        ``W_t + A W_x = 0``. The method builds ``A`` and orders its eigenvalues downward.
        The largest is the fast wave, the second the Alfvén wave and the third the slow
        wave. The vector is scaled so that ``rho`` (fast, slow) or ``B_2`` (Alfvén) is 1.

        Args:
            gamma: The ratio of specific heats.

        Returns:
            The seven components of the eigenvector.

        Raises:
            ValueError: If the speed of the mode meets that of a neighbouring one, so that
                its eigenvector is not unique, or the vector is not real.
        """
        rho, p = self.density, self.pressure
        b_n = self.field * math.cos(self.angle)
        b_1 = self.field * math.sin(self.angle)
        matrix = torch.zeros(7, 7, dtype=torch.float64)
        matrix[0, 1] = rho
        matrix[1, 4], matrix[1, 6] = b_1 / rho, 1.0 / rho
        matrix[2, 4] = matrix[3, 5] = -b_n / rho
        matrix[4, 2] = matrix[5, 3] = -b_n
        matrix[4, 1] = b_1
        matrix[6, 1] = gamma * p
        values, vectors = torch.linalg.eig(matrix)
        order = torch.argsort(values.real, descending=True)
        rank = {"fast": 0, "alfven": 1, "slow": 2}[self.mode]
        speeds = values.real[order]
        scale = float(speeds[0])
        neighbours = (speeds[rank - 1] if rank else None, speeds[rank + 1])
        if any(
            other is not None
            and abs(float(speeds[rank] - other)) < _SIMPLE_EIGENVALUE * scale
            for other in neighbours
        ):
            raise ValueError(
                f"the {self.mode} mode is degenerate at angle {self.angle}: its speed "
                "meets a neighbouring one"
            )
        vector = vectors[:, order[rank]]
        index = 0 if self.mode in ("fast", "slow") else 5
        vector = vector / vector[index]
        if float(vector.imag.abs().max()) > 1e-9:
            raise ValueError(f"the {self.mode} mode has no real eigenvector")
        return [float(c) for c in vector.real]


def _unit(vector: Sequence[float]) -> tuple[float, float, float]:
    """Return *vector* of three components divided by its length."""
    norm = math.sqrt(sum(c * c for c in vector))
    return (vector[0] / norm, vector[1] / norm, vector[2] / norm)


def _cross(a: Sequence[float], b: Sequence[float]) -> tuple[float, float, float]:
    """Return the cross product of two vectors of three components."""
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )

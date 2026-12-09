# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The analytic NACA sections: a thickness form, a camber line and their join.

A NACA section is a thickness distribution laid on a camber line. The families differ in
which of the two they change. The 4-digit and the 5-digit sections share one thickness
distribution. The modified sections change the thickness distribution and keep the camber
line. The 5-digit sections change the camber line and keep the thickness distribution
[@Ladson1996]. This file holds the two parts and the offset that joins them. A section
is a polygon in units of the chord.

The file is separate from :mod:`neurde.obstacles.geometry` because it knows no grid. The
geometry class :class:`~neurde.obstacles.geometry.Airfoil` rasterizes a section. A design
loop uses the section without a grid. Every function is written in torch and takes the
dtype and the device of its input. Every parameter of a section is a number or a tensor,
so a loop can differentiate a section with respect to its parameters.

The 6-, 7- and 8-series sections come from inverse design. They have no closed form and
no entry here.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Final, Protocol

import torch
from torch import Tensor

__all__ = [
    "AirfoilSection",
    "CamberLine",
    "FourDigitThickness",
    "ModifiedFourDigitThickness",
    "NoCamber",
    "Scalar",
    "ThickForm",
    "ThreeDigitCamber",
    "TwoDigitCamber",
    "parse_designation",
]

type Scalar = float | Tensor
"""A parameter of a section: a number, or a tensor that a design loop differentiates."""

NOSE_COEFFICIENT: Final = 0.2969
"""The coefficient ``a0`` of ``sqrt(x)`` in the 4-digit thickness equation
[@Ladson1996]."""

FOUR_DIGIT_COEFFICIENTS: Final = (0.2969, -0.1260, -0.3516, 0.2843)
"""The coefficients ``a0`` to ``a3`` of the 4-digit thickness equation [@Ladson1996]."""

OPEN_EDGE_COEFFICIENT: Final = -0.1015
"""
The coefficient ``a4`` of the 4-digit equation.

It leaves a trailing edge that is open.
"""

DESIGN_THICKNESS: Final = 0.20
"""
The thickness ratio of the design ordinates.

Other thickness ratios scale them.
"""

DESIGN_EDGE_HALF_THICKNESS: Final = 0.002
"""The half thickness at the trailing edge of the design ordinates [@Ladson1996]."""

EDGE_SLOPE_TABLE: Final = (
    (0.2, 0.200),
    (0.3, 0.234),
    (0.4, 0.315),
    (0.5, 0.465),
    (0.6, 0.700),
)
"""
The trailing-edge slope ``d1`` of the modified 4-digit thickness form.

Each pair is the chordwise position of the maximum thickness and the slope that avoids a
reversal of curvature [@Ladson1996].
"""

DESIGN_LIFT_OF_TABLE: Final = 0.3
"""The design lift coefficient of the tabulated 3-digit camber lines."""

THREE_DIGIT_TABLE: Final = {
    1: (0.0580, 361.400),
    2: (0.1260, 51.640),
    3: (0.2025, 15.957),
    4: (0.2900, 6.643),
    5: (0.3910, 3.230),
}
"""
The constants of the 3-digit camber lines.

The key is the digit ``P``, so the maximum camber is at ``P / 20`` of the chord. The
value is the position ``r`` where the second derivative reaches zero and the constant
``k1`` [@Ladson1996].
"""

THREE_DIGIT_REFLEX_TABLE: Final = {
    2: (0.1300, 51.990, 0.000764),
    3: (0.2170, 15.793, 0.00677),
    4: (0.3180, 6.520, 0.0303),
    5: (0.4410, 3.191, 0.1355),
}
"""
The constants of the 3-digit reflex camber lines.

The key is the digit ``P``. The value is ``r``, ``k1`` and the ratio ``k2 / k1``
[@Ladson1996].
"""


class ThickForm(Protocol):
    """A thickness distribution: the half thickness of a section along its chord."""

    def half_thickness(self, x: Tensor) -> Tensor:
        """
        Return the half thickness at the chordwise stations *x*.

        Args:
            x: The stations, as fractions of the chord from the leading edge, in [0, 1].

        Returns:
            The half thickness, as a fraction of the chord, at each station.
        """
        ...


class CamberLine(Protocol):
    """A camber line: the ordinate and the slope of the mean line of a section."""

    def ordinate(self, x: Tensor) -> Tensor:
        """
        Return the camber line ordinate at the chordwise stations *x*.

        Args:
            x: The stations, as fractions of the chord from the leading edge, in [0, 1].

        Returns:
            The ordinate, as a fraction of the chord, at each station.
        """
        ...

    def slope(self, x: Tensor) -> Tensor:
        """
        Return the slope ``dy/dx`` of the camber line at the stations *x*.

        Args:
            x: The stations, as fractions of the chord from the leading edge, in [0, 1].

        Returns:
            The slope at each station.
        """
        ...


def _require_float_in(name: str, value: Scalar, low: float, high: float) -> None:
    """
    Refuse a number outside ``[low, high]``.

    A tensor passes unchecked.

    Raises:
        ValueError: If *value* is a number outside ``[low, high]``.
    """
    if isinstance(value, Tensor):
        return
    if not low <= value <= high:
        raise ValueError(f"{name} must be in [{low}, {high}], got {value}")


@dataclass(frozen=True, slots=True)
class FourDigitThickness:
    """
    The thickness distribution of the 4-digit and 5-digit sections.

    The half thickness is ``5 t (a0 sqrt(x) + a1 x + a2 x^2 + a3 x^3 + a4 x^4)``. The
    constants meet five conditions of the 20 percent section very closely. Those are the
    maximum at 30 percent chord, the ordinate and the angle at the trailing edge, and
    one point on the nose [@Ladson1996].

    Args:
        thickness: The thickness ratio ``t``, as a fraction of the chord.
        closed_trailing_edge: If true, ``a4`` makes the half thickness zero at the
            trailing edge. If false, ``a4`` is -0.1015 and the trailing edge is open.

    Raises:
        ValueError: If ``thickness`` is not in (0, 1].
    """

    thickness: Scalar
    closed_trailing_edge: bool = False

    def __post_init__(self) -> None:
        """Check the thickness ratio."""
        _require_float_in("thickness", self.thickness, 1e-12, 1.0)

    def half_thickness(self, x: Tensor) -> Tensor:
        """
        Return the half thickness at the chordwise stations *x*.

        Args:
            x: The stations, as fractions of the chord from the leading edge, in [0, 1].

        Returns:
            The half thickness, as a fraction of the chord, at each station.
        """
        a0, a1, a2, a3 = FOUR_DIGIT_COEFFICIENTS
        a4 = (
            -(a0 + a1 + a2 + a3) if self.closed_trailing_edge else OPEN_EDGE_COEFFICIENT
        )
        shape = a0 * torch.sqrt(x) + x * (a1 + x * (a2 + x * (a3 + a4 * x)))
        return 5.0 * self.thickness * shape


def _edge_slope(position: Tensor) -> Tensor:
    """Return the trailing-edge slope ``d1`` by linear interpolation of the table."""
    knots = position.new_tensor([row[0] for row in EDGE_SLOPE_TABLE])
    values = position.new_tensor([row[1] for row in EDGE_SLOPE_TABLE])
    upper = torch.searchsorted(knots, position.detach()).clamp(1, len(knots) - 1)
    fraction = (position - knots[upper - 1]) / (knots[upper] - knots[upper - 1])
    return values[upper - 1] + fraction * (values[upper] - values[upper - 1])


@dataclass(frozen=True, slots=True)
class ModifiedFourDigitThickness:
    """
    The thickness distribution of the modified 4-digit and 5-digit sections.

    The half thickness is a cubic in ``sqrt(x)`` from the leading edge to the maximum, and
    a cubic in ``1 - x`` from the maximum to the trailing edge. The two cubics meet at the
    maximum with the same value, slope and curvature. The nose index sets the radius of
    the nose. The position of the maximum is a tenth of the chord in a designation, such
    as 4 in ``0012-64``. The slope at the trailing edge comes from a table of five
    positions [@Ladson1996]. A position between two entries takes a linear
    interpolation. The interpolation is not a NACA choice.

    Args:
        thickness: The thickness ratio ``t``, as a fraction of the chord.
        max_position: The chordwise position of the maximum thickness, in [0.2, 0.6].
        nose_index: The leading-edge radius index ``I``. Index 6 gives the nose of the
            4-digit section. Index 0 gives a sharp nose. Index 9 gives three times the
            radius of index 6.
        closed_trailing_edge: If true, the half thickness is zero at the trailing edge.

    Raises:
        ValueError: If ``thickness`` is not in (0, 1], ``max_position`` is not in
            [0.2, 0.6] or ``nose_index`` is not in [0, 9].
    """

    thickness: Scalar
    max_position: Scalar
    nose_index: float
    closed_trailing_edge: bool = False

    def __post_init__(self) -> None:
        """Check the parameters."""
        _require_float_in("thickness", self.thickness, 1e-12, 1.0)
        _require_float_in("max_position", self.max_position, 0.2, 0.6)
        _require_float_in("nose_index", self.nose_index, 0.0, 9.0)

    def half_thickness(self, x: Tensor) -> Tensor:
        """
        Return the half thickness at the chordwise stations *x*.

        Args:
            x: The stations, as fractions of the chord from the leading edge, in [0, 1].

        Returns:
            The half thickness, as a fraction of the chord, at each station.
        """
        m = torch.as_tensor(self.max_position, dtype=x.dtype, device=x.device)
        half = DESIGN_THICKNESS / 2.0
        edge = 0.0 if self.closed_trailing_edge else DESIGN_EDGE_HALF_THICKNESS
        rise = half - edge
        behind = 1.0 - m
        d1 = _edge_slope(m)
        a0 = (
            NOSE_COEFFICIENT * math.sqrt(3.0)
            if self.nose_index == 9
            else NOSE_COEFFICIENT * self.nose_index / 6.0
        )
        curvature = (2.0 * d1 * behind - 6.0 * rise) / behind**2
        b1 = half - a0 * torch.sqrt(m)
        b2 = -a0 / (2.0 * torch.sqrt(m))
        b3 = curvature + a0 / (4.0 * m**1.5)
        a3 = (b1 - m * b2 + m**2 * b3 / 2.0) / m**3
        a2 = b3 / 2.0 - 3.0 * m * a3
        a1 = b2 - m * b3 + 3.0 * m**2 * a3
        d3 = (d1 - 2.0 * rise / behind) / behind**2
        d2 = -rise / behind**2 - 2.0 * d3 * behind
        left = a0 * torch.sqrt(x) + x * (a1 + x * (a2 + x * a3))
        back = 1.0 - x
        right = edge + back * (d1 + back * (d2 + back * d3))
        return (self.thickness / DESIGN_THICKNESS) * torch.where(x <= m, left, right)


@dataclass(frozen=True, slots=True)
class NoCamber:
    """The camber line of a symmetric section: a straight chord."""

    def ordinate(self, x: Tensor) -> Tensor:
        """
        Return the camber line ordinate at the chordwise stations *x*.

        Args:
            x: The stations, as fractions of the chord from the leading edge.

        Returns:
            Zero at every station.
        """
        return torch.zeros_like(x)

    def slope(self, x: Tensor) -> Tensor:
        """
        Return the slope of the camber line at the stations *x*.

        Args:
            x: The stations, as fractions of the chord from the leading edge.

        Returns:
            Zero at every station.
        """
        return torch.zeros_like(x)


@dataclass(frozen=True, slots=True)
class TwoDigitCamber:
    """
    The camber line of the 4-digit sections: two parabolic arcs.

    The arcs join at the maximum with the same value and slope [@Ladson1996].

    Args:
        max_camber: The maximum ordinate ``p``, as a fraction of the chord.
        position: The chordwise position ``m`` of the maximum, in (0, 1).

    Raises:
        ValueError: If ``max_camber`` is not in [0, 1) or ``position`` is not in (0, 1).
    """

    max_camber: Scalar
    position: Scalar

    def __post_init__(self) -> None:
        """Check the parameters."""
        _require_float_in("max_camber", self.max_camber, 0.0, 1.0)
        _require_float_in("position", self.position, 1e-12, 1.0 - 1e-12)

    def ordinate(self, x: Tensor) -> Tensor:
        """
        Return the camber line ordinate at the chordwise stations *x*.

        Args:
            x: The stations, as fractions of the chord from the leading edge, in [0, 1].

        Returns:
            The ordinate, as a fraction of the chord, at each station.
        """
        m, p = self.position, self.max_camber
        fore = p / m**2 * (2.0 * m * x - x**2)
        aft = p / (1.0 - m) ** 2 * (1.0 - 2.0 * m + 2.0 * m * x - x**2)
        return torch.where(x < m, fore, aft)

    def slope(self, x: Tensor) -> Tensor:
        """
        Return the slope of the camber line at the stations *x*.

        Args:
            x: The stations, as fractions of the chord from the leading edge, in [0, 1].

        Returns:
            The slope at each station.
        """
        m, p = self.position, self.max_camber
        fore = 2.0 * p / m**2 * (m - x)
        aft = 2.0 * p / (1.0 - m) ** 2 * (m - x)
        return torch.where(x < m, fore, aft)


@dataclass(frozen=True, slots=True)
class ThreeDigitCamber:
    """
    The camber line of the 5-digit sections: a cubic that ends in a straight line.

    The second derivative is ``k1 (x - r)`` ahead of ``r`` and zero behind it. The
    reflex line is positive behind ``r``, and its theoretical pitching moment about the
    quarter chord is zero. The constants ``r`` and ``k1`` come from a table for the five
    positions of the maximum camber [@Ladson1996]. The table gives them at a design lift
    coefficient of 0.3. The constant ``k1`` scales linearly with the design lift
    coefficient.

    Args:
        design_lift: The design lift coefficient. The digit ``L`` of a designation gives
            ``0.15 L``.
        position_index: The digit ``P``. The maximum camber is at ``P / 20`` of the chord.
            It is 1 to 5 for a standard line and 2 to 5 for a reflex line.
        reflex: If true, the line is the reflex line.

    Raises:
        ValueError: If ``position_index`` has no entry in the table of the line.
    """

    design_lift: Scalar
    position_index: int
    reflex: bool = False

    def __post_init__(self) -> None:
        """Check that the table has the position."""
        table = THREE_DIGIT_REFLEX_TABLE if self.reflex else THREE_DIGIT_TABLE
        if self.position_index not in table:
            raise ValueError(
                f"the {'reflex ' if self.reflex else ''}3-digit camber line has "
                f"position digits {sorted(table)}, got {self.position_index}"
            )

    def _constants(self) -> tuple[float, Scalar, float]:
        """Return ``r``, ``k1`` for the design lift and the ratio ``k2 / k1``."""
        if self.reflex:
            r, k1, ratio = THREE_DIGIT_REFLEX_TABLE[self.position_index]
        else:
            (r, k1), ratio = THREE_DIGIT_TABLE[self.position_index], 0.0
        return r, k1 * self.design_lift / DESIGN_LIFT_OF_TABLE, ratio

    def ordinate(self, x: Tensor) -> Tensor:
        """
        Return the camber line ordinate at the chordwise stations *x*.

        Args:
            x: The stations, as fractions of the chord from the leading edge, in [0, 1].

        Returns:
            The ordinate, as a fraction of the chord, at each station.
        """
        r, k1, ratio = self._constants()
        if self.reflex:
            rest = -ratio * (1.0 - r) ** 3 * x - r**3 * x + r**3
            fore = (x - r) ** 3 + rest
            aft = ratio * (x - r) ** 3 + rest
        else:
            fore = x**3 - 3.0 * r * x**2 + r**2 * (3.0 - r) * x
            aft = r**3 * (1.0 - x)
        return k1 / 6.0 * torch.where(x < r, fore, aft)

    def slope(self, x: Tensor) -> Tensor:
        """
        Return the slope of the camber line at the stations *x*.

        Args:
            x: The stations, as fractions of the chord from the leading edge, in [0, 1].

        Returns:
            The slope at each station.
        """
        r, k1, ratio = self._constants()
        if self.reflex:
            rest = -ratio * (1.0 - r) ** 3 - r**3
            fore = 3.0 * (x - r) ** 2 + rest
            aft = 3.0 * ratio * (x - r) ** 2 + rest
        else:
            fore = 3.0 * x**2 - 6.0 * r * x + r**2 * (3.0 - r)
            aft = torch.full_like(x, -(r**3))
        return k1 / 6.0 * torch.where(x < r, fore, aft)


@dataclass(frozen=True, slots=True)
class AirfoilSection:
    """
    A NACA section: a thickness distribution laid on a camber line.

    The upper and lower surfaces lie at the half thickness from the camber line, measured
    along the normal of the camber line. At station ``x`` with camber slope angle
    ``delta``, the upper surface is at ``(x - t sin(delta), y_c + t cos(delta))``. The
    lower surface has the opposite offset [@Ladson1996]. Any thickness distribution
    and any camber line combine. A pair of a camber and a thickness can fold a surface
    over itself, as the 2224 section does on its lower surface.

    Args:
        thickness: The thickness distribution.
        camber: The camber line.
    """

    thickness: ThickForm
    camber: CamberLine

    def surfaces(self, x: Tensor) -> tuple[Tensor, Tensor]:
        """
        Return the upper and the lower surface at the stations *x*.

        Args:
            x: The stations, as fractions of the chord from the leading edge, shape
                ``(N,)``.

        Returns:
            The upper surface and the lower surface, each of shape ``(N, 2)``, in units
            of the chord. Column 0 is along the chord, column 1 is across it.
        """
        half = self.thickness.half_thickness(x)
        camber = self.camber.ordinate(x)
        delta = torch.atan(self.camber.slope(x))
        sine, cosine = torch.sin(delta), torch.cos(delta)
        upper = torch.stack([x - half * sine, camber + half * cosine], dim=-1)
        lower = torch.stack([x + half * sine, camber - half * cosine], dim=-1)
        return upper, lower

    def polygon(
        self, points: int, *, dtype: torch.dtype, device: torch.device
    ) -> Tensor:
        """
        Return the closed outline of the section.

        The stations follow a cosine law, ``x = (1 - cos(pi s)) / 2``, so that they cluster
        at the nose and at the trailing edge. The outline runs from the leading edge along
        the lower surface to the trailing edge and back along the upper surface. It is
        counter-clockwise, with the chord along +x and the upper surface at +y. The
        leading edge is the first vertex and appears once. The closing edge from the last
        vertex to the first is implicit.

        Args:
            points: The number of stations on each surface, at least 2.
            dtype: The floating-point type of the outline.
            device: The device of the outline.

        Returns:
            The vertices, shape ``(2 * points - 1, 2)``, in units of the chord.

        Raises:
            ValueError: If ``points`` is below 2.
        """
        if points < 2:
            raise ValueError(f"a section needs at least 2 stations, got {points}")
        s = torch.linspace(0.0, 1.0, points, dtype=dtype, device=device)
        upper, lower = self.surfaces(0.5 * (1.0 - torch.cos(math.pi * s)))
        return torch.cat([lower, upper.flip(0)[:-1]])


_FOUR_DIGIT = re.compile(r"(\d)(\d)(\d\d)(?:-(\d)(\d))?")
_FIVE_DIGIT = re.compile(r"(\d)(\d)(\d)(\d\d)(?:-(\d)(\d))?")


def _thickness_form(
    thickness: Scalar, modifier: tuple[str, str] | None, *, closed: bool
) -> ThickForm:
    """Return the standard thickness form, or the modified one for a ``-IT`` suffix."""
    if modifier is None:
        return FourDigitThickness(thickness, closed_trailing_edge=closed)
    index, position = modifier
    return ModifiedFourDigitThickness(
        thickness,
        max_position=int(position) / 10.0,
        nose_index=float(int(index)),
        closed_trailing_edge=closed,
    )


def parse_designation(
    designation: str,
    *,
    closed_trailing_edge: bool = False,
    thickness: Scalar | None = None,
) -> AirfoilSection:
    """
    Build the section of a NACA designation.

    A 4-digit designation is ``MPTT``. The camber is ``M / 100`` of the chord at ``P / 10``
    of the chord, and the thickness is ``TT / 100``. A 5-digit designation is ``LPQTT``. The
    design lift coefficient is ``0.15 L``, the maximum camber is at ``P / 20`` of the chord,
    ``Q`` is 0 for a standard camber line and 1 for a reflex one, and ``TT`` is as before.
    A suffix ``-IT`` of either designation selects the modified thickness form, with
    nose index ``I`` and the maximum thickness at ``T`` tenths of the chord. A 4-digit designation
    with zero camber and zero position is a symmetric section.

    Args:
        designation: The designation, such as ``0012``, ``2412``, ``23012`` or
            ``0012-64``, without the prefix ``NACA``.
        closed_trailing_edge: If true, the half thickness is zero at the trailing edge.
        thickness: The thickness ratio, as a fraction of the chord. It replaces the digits
            ``TT`` of the designation, which then only name the camber line and the
            thickness form. ``None`` keeps the digits.

    Returns:
        The section.

    Raises:
        ValueError: If the designation is not a 4-digit or 5-digit designation, a
            4-digit camber has no position or a position has no camber, the thickness is
            zero, or a camber line has no table entry.
    """
    text = designation.strip()
    if len(text.split("-")[0]) == 4:
        match = _FOUR_DIGIT.fullmatch(text)
        if match is None:
            raise ValueError(f"{designation!r} is not a NACA 4-digit designation")
        camber_digit, position_digit, thickness_digits, *suffix = match.groups()
        modifier = (suffix[0], suffix[1]) if suffix[0] is not None else None
        maximum, position = int(camber_digit) / 100.0, int(position_digit) / 10.0
        if (maximum > 0.0) != (position > 0.0):
            raise ValueError(
                f"NACA {designation}: the camber and its position are both zero or "
                "both positive"
            )
        camber: CamberLine = (
            TwoDigitCamber(maximum, position) if maximum > 0.0 else NoCamber()
        )
    elif len(text.split("-")[0]) == 5:
        match = _FIVE_DIGIT.fullmatch(text)
        if match is None:
            raise ValueError(f"{designation!r} is not a NACA 5-digit designation")
        lift_digit, position_digit, reflex_digit, thickness_digits, *suffix = (
            match.groups()
        )
        modifier = (suffix[0], suffix[1]) if suffix[0] is not None else None
        if reflex_digit not in "01":
            raise ValueError(
                f"NACA {designation}: the third digit is 0 or 1, got {reflex_digit}"
            )
        if int(lift_digit) == 0:
            raise ValueError(f"NACA {designation}: the design lift digit is not zero")
        camber = ThreeDigitCamber(
            design_lift=0.15 * int(lift_digit),
            position_index=int(position_digit),
            reflex=reflex_digit == "1",
        )
    else:
        raise ValueError(
            f"{designation!r} is not a NACA 4-digit or 5-digit designation, such as "
            "0012, 2412, 23012 or 0012-64"
        )
    ratio = int(thickness_digits) / 100.0 if thickness is None else thickness
    if thickness is None and ratio == 0.0:
        raise ValueError(f"NACA {designation}: the thickness is zero")
    return AirfoilSection(
        _thickness_form(ratio, modifier, closed=closed_trailing_edge), camber
    )

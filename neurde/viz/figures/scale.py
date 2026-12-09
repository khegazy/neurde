# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The one place colour ranges are decided.

A quantity is *signed* or *positive*. A signed quantity has a meaningful zero: velocity,
a difference or a perturbation. It is drawn on a diverging map with limits centred on
zero. A positive quantity, such as density or pressure, is drawn on a sequential map
between its extremes. :data:`FIELD_MEANING` names that meaning for the fields the code
knows. :func:`scale_for` turns it into a :class:`ColorScale` for a figure, and the video
calibrator reads the same table.

A builder names the rule it wants and the rule resolves numeric limits, so no backend
chooses a range of its own. Only finite values count. Where the data span nothing
(constant, empty or non-finite), the limits widen as each rule says.

The builders, the Plotly backend and ``neurde.viz.video`` import these rules. A separate
file gives a quantity one look in every figure and video.
"""

from __future__ import annotations

from collections.abc import Sequence
from types import MappingProxyType
from typing import Literal

import numpy as np

from neurde.config.components.plots import YScale
from neurde.utils.tensor import dtype_tiny
from neurde.viz.figures.spec import SYMLOG_LINSCALE, ColorScale

# The colour range of a pooled percentile rule, and of the streamed video scale.
LOW_PERCENTILE = 1.0
HIGH_PERCENTILE = 99.0

# A positive quantity spanning this many decades gets a symlog axis unless told otherwise.
SYMLOG_MIN_RATIO = 1e3
SYMLOG_MAX_RATIO = 1e12

# The linear core of a symlog axis starts at this quantile of the positive values, but
# not below this fraction of the largest one (a few outliers cannot shrink it to nothing)
# nor below an absolute floor (all values tiny).
SYMLOG_THRESHOLD_QUANTILE = 0.01
SYMLOG_THRESHOLD_FRACTION = 1e-8
SYMLOG_THRESHOLD_FLOOR = 1e-14

# A min/max range that spans nothing (a flat field) widens by this much on each side.
EMPTY_RANGE_PAD = 1e-12
# The same for a range measured in decades or symlog positions.
EMPTY_POSITION_PAD = 0.5
# A line panel's y range is the data's widened by this fraction of their span each side.
Y_PAD_FRACTION = 0.05
# A line panel of one constant value shows it centred, half its magnitude to each side
# (one unit to each side of zero).
FLAT_RELATIVE_HALF_SPAN = 0.5

# The one sequential and the one diverging map. Every figure and video uses these, so a
# kind of quantity has one look everywhere; neither carries a meaning of its own.
SEQUENTIAL_CMAP = "viridis"
DIVERGING_CMAP = "RdBu_r"

type Meaning = Literal["signed", "positive"]
# What is done to a recorded field to show another quantity of it (``grad:<field>``).
type Derivative = Literal["gradient_magnitude"]

# What a field means. Not in the variable catalog, which carries no sign metadata.
FIELD_MEANING: MappingProxyType[str, Meaning] = MappingProxyType(
    {
        "velocity": "signed",
        "momentum_density": "signed",
        "magnetic_field": "signed",
        "current": "signed",
        "divergence_b": "signed",
        "vorticity": "signed",
        "dilatation": "signed",
        "density": "positive",
        "height": "positive",
        "pressure": "positive",
        "temperature": "positive",
        "energy_density": "positive",
        "specific_energy": "positive",
        "mach": "positive",
        "stability_scale": "positive",
    }
)

# What a derived quantity means whatever the field it is derived from: a magnitude is
# never negative.
DERIVATIVE_MEANING: MappingProxyType[Derivative, Meaning] = MappingProxyType(
    {"gradient_magnitude": "positive"}
)

# A field outside the table is signed when its data run to both sides of zero and the
# smaller side is at least this fraction of the larger: a positive field with a small
# numerical undershoot stays sequential.
STRADDLE_FRACTION = 0.1


def _finite(arrays: Sequence[np.ndarray]) -> np.ndarray:
    pooled = np.concatenate([np.asarray(a, dtype=np.float64).ravel() for a in arrays])
    return pooled[np.isfinite(pooled)]


def meaning_of(field: str, derivative: Derivative | None = None) -> Meaning | None:
    """
    Return the meaning of a field, or of a derivative of it.

    A derivative takes precedence (:data:`DERIVATIVE_MEANING`). A field that
    :data:`FIELD_MEANING` does not name has no meaning.

    Args:
        field: Name of the recorded field.
        derivative: The derivative that the panel shows, or ``None`` for the field
            itself.

    Returns:
        ``"signed"`` or ``"positive"``, or ``None`` for an unknown field.
    """
    if derivative is not None:
        return DERIVATIVE_MEANING[derivative]
    return FIELD_MEANING.get(field)


def is_signed(field: str, derivative: Derivative | None = None) -> bool | None:
    """
    Tell whether a quantity is signed.

    Args:
        field: Name of the recorded field.
        derivative: The derivative that the panel shows, or ``None`` for the field
            itself.

    Returns:
        ``True`` for a signed quantity and ``False`` for a positive one. ``None`` for a
        field that :data:`FIELD_MEANING` does not name (see :func:`meaning_of`).
    """
    meaning = meaning_of(field, derivative)
    return None if meaning is None else meaning == "signed"


def is_positive(field: str, derivative: Derivative | None = None) -> bool:
    """
    Tell whether a quantity is positive.

    A positive quantity can take a log-like axis (see :func:`meaning_of`).

    Args:
        field: Name of the recorded field.
        derivative: The derivative that the panel shows, or ``None`` for the field
            itself.

    Returns:
        ``True`` for a positive quantity. ``False`` for a signed or an unknown one.
    """
    return meaning_of(field, derivative) == "positive"


def straddles_zero(low: float, high: float) -> bool:
    """
    Tell whether a range runs decisively to both sides of zero.

    The smaller side must be at least :data:`STRADDLE_FRACTION` of the larger.

    Args:
        low: Lower end of the range.
        high: Upper end of the range.

    Returns:
        ``True`` if the range straddles zero.
    """
    if not low < 0.0 < high:
        return False
    return min(-low, high) >= STRADDLE_FRACTION * max(-low, high)


def resolve_signed(signed: bool | None, arrays: Sequence[np.ndarray]) -> bool:
    """
    Decide whether a quantity is signed.

    A given value stands. For an unknown field (``None``) the function tests whether the
    finite values of all arrays pooled :func:`straddles_zero`. It decides once for a
    figure, from every array the figure draws, so colours never depend on which part a
    reader looks at.

    Args:
        signed: ``True``, ``False``, or ``None`` for a quantity the code does not know.
        arrays: The arrays that the figure draws.

    Returns:
        ``True`` if the quantity is signed.
    """
    if signed is not None:
        return signed
    finite = _finite(arrays)
    return bool(finite.size) and straddles_zero(
        float(finite.min()), float(finite.max())
    )


def widen_empty_range(
    low: float, high: float, *, symmetric: bool
) -> tuple[float, float]:
    """
    Widen a range that spans nothing.

    Args:
        low: Lower end of the range.
        high: Upper end of the range.
        symmetric: Whether the range is centred on zero.

    Returns:
        The range as given, or where ``low`` and ``high`` coincide ``(-1, 1)`` for a
        symmetric range and ``(low, low + 1)`` otherwise.
    """
    if high != low:
        return low, high
    return (-1.0, 1.0) if symmetric else (low, low + 1.0)


def percentile_range(
    arrays: Sequence[np.ndarray],
    lo: float,
    hi: float,
    *,
    symmetric: bool,
    cmap: str,
) -> ColorScale:
    """
    Return the colour scale of a percentile range of pooled arrays.

    The range runs from the ``lo`` to the ``hi`` percentile of the values of all arrays
    pooled. With ``symmetric``, it is ``±`` the ``hi`` percentile of their magnitudes. A
    range that spans nothing becomes ``[-1, 1]`` (symmetric) or ``[v, v + 1]``.

    Args:
        arrays: The arrays to pool. Only finite values count.
        lo: Lower percentile, from 0 to 100.
        hi: Upper percentile, from 0 to 100.
        symmetric: Whether the limits are centred on zero.
        cmap: Name of a matplotlib colormap.

    Returns:
        The colour scale. With no finite value it is ``[-1, 1]`` (symmetric) or
        ``[0, 1]``.
    """
    finite = _finite(arrays)
    if finite.size == 0:
        return ColorScale(cmap, -1.0 if symmetric else 0.0, 1.0)
    if symmetric:
        bound = float(np.percentile(np.abs(finite), hi))
        low, high = -bound, bound
    else:
        low, high = (float(v) for v in np.percentile(finite, [lo, hi]))
    low, high = widen_empty_range(low, high, symmetric=symmetric)
    return ColorScale(cmap, low, high)


def data_limits(
    arrays: Sequence[np.ndarray], *, symmetric: bool
) -> tuple[float, float]:
    """
    Return the smallest and the largest value of pooled arrays.

    With ``symmetric``, the limits are ``±`` the largest magnitude. A range that spans
    nothing widens by :data:`EMPTY_RANGE_PAD` on each side. The range is ``[0, 1]`` when
    no value is finite.

    Args:
        arrays: The arrays to pool. Only finite values count.
        symmetric: Whether the limits are centred on zero.

    Returns:
        The lower and the upper limit.
    """
    finite = _finite(arrays)
    if finite.size == 0:
        return (-1.0, 1.0) if symmetric else (0.0, 1.0)
    low, high = float(finite.min()), float(finite.max())
    if symmetric:
        high = max(abs(low), abs(high))
        low = -high
    if high == low:
        low, high = low - EMPTY_RANGE_PAD, high + EMPTY_RANGE_PAD
    return low, high


def min_max_range(
    arrays: Sequence[np.ndarray], *, symmetric: bool, cmap: str
) -> ColorScale:
    """
    Return the colour scale of the raw minimum and maximum of pooled arrays.

    See :func:`data_limits`.

    Args:
        arrays: The arrays to pool. Only finite values count.
        symmetric: Whether the limits are centred on zero.
        cmap: Name of a matplotlib colormap.

    Returns:
        The colour scale.
    """
    low, high = data_limits(arrays, symmetric=symmetric)
    return ColorScale(cmap, low, high)


def scale_for(
    signed: bool | None, arrays: Sequence[np.ndarray], *, percentile: bool = False
) -> ColorScale:
    """
    Return the colour scale of pooled arrays, by the meaning of the quantity.

    A signed quantity gets :data:`DIVERGING_CMAP` and ``±`` its largest magnitude. A
    positive one gets :data:`SEQUENTIAL_CMAP` and its extent. For ``None`` the data
    decide (see :func:`resolve_signed`). With ``percentile`` the limits are the
    :data:`LOW_PERCENTILE` to :data:`HIGH_PERCENTILE` ones (:func:`percentile_range`).
    Otherwise they are the raw ones (:func:`min_max_range`).

    Args:
        signed: ``True``, ``False``, or ``None`` for a quantity the code does not know.
        arrays: The arrays to pool. Only finite values count.
        percentile: Whether to use percentile limits.

    Returns:
        The colour scale.
    """
    symmetric = resolve_signed(signed, arrays)
    cmap = DIVERGING_CMAP if symmetric else SEQUENTIAL_CMAP
    if percentile:
        return percentile_range(
            arrays, LOW_PERCENTILE, HIGH_PERCENTILE, symmetric=symmetric, cmap=cmap
        )
    return min_max_range(arrays, symmetric=symmetric, cmap=cmap)


def fixed(vmin: float, vmax: float, *, cmap: str) -> ColorScale:
    """
    Return the colour scale with the limits as given.

    Args:
        vmin: Lower colour limit.
        vmax: Upper colour limit.
        cmap: Name of a matplotlib colormap.

    Returns:
        The colour scale.

    Raises:
        ValueError: If ``vmin`` is not less than ``vmax``.
    """
    if not vmin < vmax:
        raise ValueError(f"colour limits need vmin < vmax, got ({vmin}, {vmax})")
    return ColorScale(cmap, vmin, vmax)


def symlog(values: np.ndarray, linthresh: float) -> np.ndarray:
    """
    Return the position of values on a symlog axis.

    The axis has base 10 and the linear width :data:`SYMLOG_LINSCALE`. It is linear
    inside ``±linthresh`` and logarithmic outside. It is the transform of the matplotlib
    ``"symlog"`` scale, so a backend without that axis type can draw the same.

    Args:
        values: Values in data units.
        linthresh: Half-width of the linear core, in data units.

    Returns:
        The positions, the shape of ``values``.
    """
    adjusted = SYMLOG_LINSCALE / (1.0 - 1.0 / 10.0)
    magnitude = np.abs(values)
    inside = magnitude <= linthresh
    with np.errstate(divide="ignore", invalid="ignore"):
        outside = (
            np.sign(values)
            * linthresh
            * (adjusted + np.log10(np.where(inside, linthresh, magnitude) / linthresh))
        )
    return np.where(inside, values * adjusted, outside)


def symlog_inverse(positions: np.ndarray, linthresh: float) -> np.ndarray:
    """
    Return the values that :func:`symlog` puts at the given positions.

    Args:
        positions: Positions on a symlog axis.
        linthresh: Half-width of the linear core, in data units.

    Returns:
        The values, the shape of ``positions``.
    """
    adjusted = SYMLOG_LINSCALE / (1.0 - 1.0 / 10.0)
    inside = np.abs(positions) <= linthresh * adjusted
    scaled = np.abs(positions) / linthresh - adjusted
    return np.where(
        inside,
        positions / adjusted,
        np.sign(positions) * linthresh * 10.0 ** np.where(inside, 0.0, scaled),
    )


def symlog_threshold(values: np.ndarray) -> float:
    """
    Return the half-width of the linear core of a symlog axis.

    The width is the :data:`SYMLOG_THRESHOLD_QUANTILE` quantile of the positive values.
    It is at least :data:`SYMLOG_THRESHOLD_FRACTION` of the largest value, and at least
    :data:`SYMLOG_THRESHOLD_FLOOR`.

    Args:
        values: Values in data units. Only finite, positive values count.

    Returns:
        The half-width. It is 1 when no value is positive.
    """
    finite = values[np.isfinite(values)]
    positive = finite[finite > 0.0]
    if positive.size == 0:
        return 1.0
    return max(
        float(np.quantile(positive, SYMLOG_THRESHOLD_QUANTILE)),
        float(positive.max()) * SYMLOG_THRESHOLD_FRACTION,
        SYMLOG_THRESHOLD_FLOOR,
    )


def auto_y_scale(values: np.ndarray) -> YScale:
    """
    Return the y scale for the given values.

    The scale is ``"symlog"`` for positive values that span 3 to 12 decades. Otherwise
    it is ``"linear"``.

    Args:
        values: Values in data units. Only finite, positive values count.

    Returns:
        ``"symlog"`` or ``"linear"``.
    """
    positive = values[np.isfinite(values) & (values > 0.0)]
    if positive.size == 0:
        return "linear"
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        ratio = float(positive.max()) / max(float(positive.min()), dtype_tiny(positive))
    if not SYMLOG_MIN_RATIO <= ratio <= SYMLOG_MAX_RATIO:
        return "linear"
    return "symlog"


def line_limits(arrays: Sequence[np.ndarray]) -> tuple[float, float]:
    """
    Return the y range of a linear line panel.

    The range is :func:`padded_limits`. Where the finite values are all one constant, it
    is centred on that constant, :data:`FLAT_RELATIVE_HALF_SPAN` of its magnitude to
    each side. A range of :data:`EMPTY_RANGE_PAD` shows nothing.

    Args:
        arrays: The arrays of the panel.

    Returns:
        The lower and the upper limit.
    """
    pooled = _finite(arrays)
    if pooled.size and pooled.min() == pooled.max():
        value = float(pooled[0])
        half = abs(value) * FLAT_RELATIVE_HALF_SPAN or 1.0
        return value - half, value + half
    return padded_limits(arrays, symmetric=False)


def log_limits(
    arrays: Sequence[np.ndarray], *, max_decades: float
) -> tuple[float, float]:
    """
    Return the y range of a log line panel.

    The range is :func:`padded_limits` of the positive values that lie within
    ``max_decades`` of the largest. The function cuts off what is smaller, such as the
    noise floor of a spectrum.

    Args:
        arrays: The arrays of the panel. The finite values must include a positive one.
        max_decades: Largest span below the maximum, in decades.

    Returns:
        The lower and the upper limit.

    Raises:
        ValueError: If no value is positive.
    """
    pooled = _finite(arrays)
    pooled = pooled[pooled > 0.0]
    if not pooled.size:
        raise ValueError("a log axis needs a positive value")
    floor = float(pooled.max()) * 10.0**-max_decades
    return padded_limits([pooled[pooled >= floor]], symmetric=False, y_scale="log")


def padded_limits(
    arrays: Sequence[np.ndarray],
    *,
    symmetric: bool,
    pad: float = Y_PAD_FRACTION,
    y_scale: YScale = "linear",
    linthresh: float = 1.0,
) -> tuple[float, float]:
    """
    Return :func:`data_limits` widened by a fraction of their span on each side.

    The result is the y range of a line panel. The span is measured along the axis as
    drawn. That is decades on a ``"log"`` axis and :func:`symlog` positions on a
    ``"symlog"`` one, so a log axis needs positive values.

    Args:
        arrays: The arrays of the panel.
        symmetric: Whether the data limits are centred on zero.
        pad: Fraction of the span added on each side.
        y_scale: Scale of the y axis.
        linthresh: Half-width of the linear core of a symlog axis, in data units.

    Returns:
        The lower and the upper limit, in data units.

    Raises:
        ValueError: If ``y_scale`` is ``"log"`` and a finite value is not positive.
    """
    if y_scale == "linear" or not _finite(arrays).size:
        low, high = data_limits(arrays, symmetric=symmetric)
        margin = pad * (high - low)
        return low - margin, high + margin
    pooled = _finite(arrays)
    if y_scale == "log":
        if np.any(pooled <= 0.0):
            raise ValueError("a log axis needs positive values")
        position = np.log10(pooled)
    else:
        position = symlog(pooled, linthresh)
    low, high = float(position.min()), float(position.max())
    if high == low:
        low, high = low - EMPTY_POSITION_PAD, high + EMPTY_POSITION_PAD
    margin = pad * (high - low)
    low, high = low - margin, high + margin
    if y_scale == "log":
        return 10.0**low, 10.0**high
    inverse = symlog_inverse(np.array([low, high]), linthresh)
    return float(inverse[0]), float(inverse[1])

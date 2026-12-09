# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Register the tracks that the library ships, under ``type: <name>``.

There are two families. The parameter schedules (``constant``, ``linear``, ``sine``,
``drift``, ``piecewise``) take scalars or vectors. They drive a number that a case
moves, such as a Mach number, a face velocity or the position of an obstacle. The source
waveforms (``sinusoid``, ``sin_cubed``, ``tanh_square``, ``am``, ``square``,
``triangle``, ``sawtooth``, ``ricker``) are dimensionless time shapes of unit amplitude.
A case binds them to the gain of a source.

:func:`neurde.config.tracks.library_kinds` imports this file on its first call, which
runs the ``register_track`` decorators. The registry is a separate file so that its
machinery loads without the library functions.

The periodic waveforms take an angular frequency ``omega``, in radians per unit of the
clock, and a ``phase``. They take an optional linear ``chirp_rate`` of that frequency.
They take ``ramp_periods`` of cosine ramp-in, 0 for none. ``ricker`` alone takes a
``frequency`` in cycles per unit of the clock, which is the convention of the wavelet
that it names. Every function is a pure function of the clock (see
:mod:`neurde.config.tracks`).
"""

from __future__ import annotations

import math
from typing import Annotated

from pydantic import Field

from neurde.config.tracks import TrackValue, register_track

Positive = Annotated[float, Field(gt=0)]


def _vector(raw: float | list[float]) -> tuple[float, ...]:
    if isinstance(raw, list):
        if not raw:
            raise ValueError("a vector must not be empty")
        return tuple(raw)
    return (raw,)


def _pack(components: tuple[float, ...]) -> TrackValue:
    return components[0] if len(components) == 1 else components


def _broadcast(**fields: tuple[float, ...]) -> dict[str, tuple[float, ...]]:
    """Broadcast length-1 vectors to a common length and reject other mismatches."""
    lengths = {len(v) for v in fields.values()}
    if len(lengths) == 1:
        return fields
    lengths.discard(1)
    if len(lengths) != 1:
        detail = ", ".join(f"{k}={len(v)}" for k, v in fields.items())
        raise ValueError(f"vector length mismatch ({detail})")
    n = lengths.pop()
    return {k: v if len(v) == n else (v[0],) * n for k, v in fields.items()}


# ---- parameter schedules ----------------------------------------------------


@register_track("constant")
def constant(x: float, *, value: float | list[float]) -> TrackValue:
    """
    Return the same value at every clock.

    Args:
        x: The clock: the physical time or the accepted-step counter, as the ``time`` of
            the track chooses. The function ignores it.
        value: The scalar or vector to return.

    Returns:
        The value. A scalar, or a vector of length 1, comes back as a float. A longer
        vector comes back as a tuple.
    """
    del x
    return _pack(_vector(value))


def _check_linear(
    *, t0: float, t1: float, y0: float | list[float], y1: float | list[float]
) -> None:
    del t0, t1
    if len(_vector(y0)) != len(_vector(y1)):
        raise ValueError(f"y0 and y1 differ in length ({y0!r} vs {y1!r})")


@register_track("linear", ends_at=lambda *, t1, **_: t1, check=_check_linear)
def linear(
    x: float,
    *,
    t0: float,
    t1: float,
    y0: float | list[float],
    y1: float | list[float],
) -> TrackValue:
    """
    Ramp linearly from ``(t0, y0)`` to ``(t1, y1)``, held outside.

    The values ``y0`` and ``y1`` are scalars or vectors of the same length. If
    ``t1 == t0``, the value steps from ``y0`` to ``y1`` at ``t1``.

    Args:
        x: The clock: the physical time or the accepted-step counter, as the ``time`` of
            the track chooses.
        t0: The clock at which the ramp starts.
        t1: The clock at which the ramp ends.
        y0: The value at and before ``t0``.
        y1: The value at and after ``t1``.

    Returns:
        The value at ``x``, a float for a scalar and a tuple for a vector.
    """
    a0, a1 = _vector(y0), _vector(y1)
    if t1 == t0:
        return _pack(a1 if x >= t1 else a0)
    if x <= t0:
        return _pack(a0)
    if x >= t1:
        return _pack(a1)
    a = (x - t0) / (t1 - t0)
    return _pack(tuple(p + a * (q - p) for p, q in zip(a0, a1, strict=True)))


def _check_sine(
    *,
    amp: float | list[float],
    omega: float | list[float],
    center: float | list[float],
    phase: float | list[float],
) -> None:
    _broadcast(
        amp=_vector(amp),
        omega=_vector(omega),
        center=_vector(center),
        phase=_vector(phase),
    )


@register_track("sine", check=_check_sine)
def sine(
    x: float,
    *,
    amp: float | list[float],
    omega: float | list[float],
    center: float | list[float] = 0.0,
    phase: float | list[float] = 0.0,
) -> TrackValue:
    """
    Return ``center + amp * sin(omega * x + phase)`` component-wise.

    Scalars broadcast to the longest vector among the four parameters.

    Args:
        x: The clock: the physical time or the accepted-step counter, as the ``time`` of
            the track chooses.
        amp: The amplitude.
        omega: The angular frequency, in radians per unit of the clock.
        center: The value about which the sine oscillates.
        phase: The phase offset, in radians.

    Returns:
        The value at ``x``, a float for scalars and a tuple for vectors.
    """
    b = _broadcast(
        amp=_vector(amp),
        omega=_vector(omega),
        center=_vector(center),
        phase=_vector(phase),
    )
    return _pack(
        tuple(
            c + a * math.sin(w * x + p)
            for a, w, c, p in zip(
                b["amp"], b["omega"], b["center"], b["phase"], strict=True
            )
        )
    )


def _check_drift(
    *,
    origin: float | list[float],
    velocity: float | list[float],
    start: float,
) -> None:
    del start
    _broadcast(origin=_vector(origin), velocity=_vector(velocity))


@register_track("drift", check=_check_drift)
def drift(
    x: float,
    *,
    origin: float | list[float],
    velocity: float | list[float],
    start: float = 0.0,
) -> TrackValue:
    """
    Return ``origin + velocity * max(x - start, 0)``: uniform motion.

    The motion starts at ``start`` and is unbounded. A scalar is a steadily turning
    angle. A vector is a position that moves in a straight line. Unlike ``linear``, the
    track is not held at an end, so it needs no end time.

    Args:
        x: The clock: the physical time or the accepted-step counter, as the ``time`` of
            the track chooses.
        origin: The value at and before ``start``.
        velocity: The rate of change of the value, per unit of the clock.
        start: The clock at which the motion starts.

    Returns:
        The value at ``x``, a float for scalars and a tuple for vectors.
    """
    b = _broadcast(origin=_vector(origin), velocity=_vector(velocity))
    elapsed = max(x - start, 0.0)
    return _pack(
        tuple(o + v * elapsed for o, v in zip(b["origin"], b["velocity"], strict=True))
    )


def _check_piecewise(*, knots: list[tuple[float, float]]) -> None:
    if not knots:
        raise ValueError("a piecewise track needs at least one knot")


@register_track("piecewise", check=_check_piecewise)
def piecewise(x: float, *, knots: list[tuple[float, float]]) -> float:
    """
    Interpolate linearly through ``(x, y)`` knots, held flat outside.

    The track is scalar only. The function sorts the knots, so their order does not
    matter.

    Args:
        x: The clock: the physical time or the accepted-step counter, as the ``time`` of
            the track chooses.
        knots: The ``(x, y)`` pairs, at least one.

    Returns:
        The value at ``x``.
    """
    ordered = sorted(knots)
    if x <= ordered[0][0]:
        return ordered[0][1]
    for (x0, y0), (x1, y1) in zip(ordered[:-1], ordered[1:], strict=True):
        if x <= x1:
            return y1 if x1 == x0 else y0 + (x - x0) / (x1 - x0) * (y1 - y0)
    return ordered[-1][1]


# ---- source waveforms -------------------------------------------------------


def _phase(x: float, omega: float, phase: float, chirp_rate: float) -> float:
    return omega * x + 0.5 * chirp_rate * x * x + phase


def _ramp(x: float, omega: float, ramp_periods: float) -> float:
    """A cosine rise from 0 to 1 over ``ramp_periods`` periods of ``omega``."""
    if ramp_periods == 0.0:
        return 1.0
    duration = ramp_periods * 2.0 * math.pi / omega
    if x <= 0.0:
        return 0.0
    if x < duration:
        return 0.5 * (1.0 - math.cos(math.pi * x / duration))
    return 1.0


@register_track("sinusoid")
def sinusoid(
    x: float,
    *,
    omega: Positive,
    phase: float = 0.0,
    chirp_rate: float = 0.0,
    ramp_periods: float = 0.0,
) -> float:
    """
    Return ``sin(omega x + chirp_rate x^2 / 2 + phase)``, ramped in.

    Args:
        x: The clock: the physical time or the accepted-step counter, as the ``time`` of
            the track chooses.
        omega: The angular frequency, in radians per unit of the clock.
        phase: The phase offset, in radians.
        chirp_rate: The linear rate of change of the angular frequency, in radians per
            unit of the clock squared.
        ramp_periods: The number of periods of ``omega`` over which the cosine ramp-in
            rises from 0 to 1. 0 means no ramp.

    Returns:
        The value of the waveform at ``x``, in ``[-1, 1]``.
    """
    return _ramp(x, omega, ramp_periods) * math.sin(_phase(x, omega, phase, chirp_rate))


@register_track("sin_cubed")
def sin_cubed(
    x: float,
    *,
    omega: Positive,
    phase: float = 0.0,
    chirp_rate: float = 0.0,
    ramp_periods: float = 0.0,
) -> float:
    """
    Return ``sin^3`` of the phase: a mild mix of the first and third harmonic.

    Args:
        x: The clock: the physical time or the accepted-step counter, as the ``time`` of
            the track chooses.
        omega: The angular frequency, in radians per unit of the clock.
        phase: The phase offset, in radians.
        chirp_rate: The linear rate of change of the angular frequency, in radians per
            unit of the clock squared.
        ramp_periods: The number of periods of ``omega`` over which the cosine ramp-in
            rises from 0 to 1. 0 means no ramp.

    Returns:
        The value of the waveform at ``x``, in ``[-1, 1]``.
    """
    return (
        _ramp(x, omega, ramp_periods)
        * math.sin(_phase(x, omega, phase, chirp_rate)) ** 3
    )


@register_track("tanh_square")
def tanh_square(
    x: float,
    *,
    omega: Positive,
    sharpness: Positive = 3.0,
    phase: float = 0.0,
    chirp_rate: float = 0.0,
    ramp_periods: float = 0.0,
) -> float:
    """
    Return a smooth square wave: ``tanh(sharpness * sin(phase))``.

    Args:
        x: The clock: the physical time or the accepted-step counter, as the ``time`` of
            the track chooses.
        omega: The angular frequency, in radians per unit of the clock.
        sharpness: The factor in the tanh. A larger value gives a squarer wave.
        phase: The phase offset, in radians.
        chirp_rate: The linear rate of change of the angular frequency, in radians per
            unit of the clock squared.
        ramp_periods: The number of periods of ``omega`` over which the cosine ramp-in
            rises from 0 to 1. 0 means no ramp.

    Returns:
        The value of the waveform at ``x``, in ``[-1, 1]``.
    """
    return _ramp(x, omega, ramp_periods) * math.tanh(
        sharpness * math.sin(_phase(x, omega, phase, chirp_rate))
    )


@register_track("am")
def am(
    x: float,
    *,
    omega: Positive,
    depth: float = 0.5,
    mod_omega: Positive | None = None,
    phase: float = 0.0,
    chirp_rate: float = 0.0,
    ramp_periods: float = 0.0,
) -> float:
    """
    Return an amplitude-modulated sinusoid.

    The modulation is ``1 + depth * cos(mod_omega * x)``.

    Args:
        x: The clock: the physical time or the accepted-step counter, as the ``time`` of
            the track chooses.
        omega: The angular frequency, in radians per unit of the clock.
        depth: The modulation depth.
        mod_omega: The angular frequency of the modulation, in radians per unit of the
            clock. ``None`` means ``omega / 4``.
        phase: The phase offset, in radians.
        chirp_rate: The linear rate of change of the angular frequency, in radians per
            unit of the clock squared.
        ramp_periods: The number of periods of ``omega`` over which the cosine ramp-in
            rises from 0 to 1. 0 means no ramp.

    Returns:
        The value of the waveform at ``x``.
    """
    modulation = omega / 4.0 if mod_omega is None else mod_omega
    return (
        _ramp(x, omega, ramp_periods)
        * (1.0 + depth * math.cos(modulation * x))
        * math.sin(_phase(x, omega, phase, chirp_rate))
    )


@register_track("square")
def square(
    x: float,
    *,
    omega: Positive,
    phase: float = 0.0,
    chirp_rate: float = 0.0,
    ramp_periods: float = 0.0,
) -> float:
    """
    Return ``sign(sin(phase))``.

    The wave is discontinuous, so a source driven by it rings (Gibbs).

    Args:
        x: The clock: the physical time or the accepted-step counter, as the ``time`` of
            the track chooses.
        omega: The angular frequency, in radians per unit of the clock.
        phase: The phase offset, in radians.
        chirp_rate: The linear rate of change of the angular frequency, in radians per
            unit of the clock squared.
        ramp_periods: The number of periods of ``omega`` over which the cosine ramp-in
            rises from 0 to 1. 0 means no ramp.

    Returns:
        The value of the waveform at ``x``, in ``[-1, 1]``.
    """
    s = math.sin(_phase(x, omega, phase, chirp_rate))
    return _ramp(x, omega, ramp_periods) * float((s > 0.0) - (s < 0.0))


@register_track("triangle")
def triangle(
    x: float,
    *,
    omega: Positive,
    phase: float = 0.0,
    chirp_rate: float = 0.0,
    ramp_periods: float = 0.0,
) -> float:
    """
    Return ``(2 / pi) arcsin(sin(phase))``.

    The wave is continuous with kinks.

    Args:
        x: The clock: the physical time or the accepted-step counter, as the ``time`` of
            the track chooses.
        omega: The angular frequency, in radians per unit of the clock.
        phase: The phase offset, in radians.
        chirp_rate: The linear rate of change of the angular frequency, in radians per
            unit of the clock squared.
        ramp_periods: The number of periods of ``omega`` over which the cosine ramp-in
            rises from 0 to 1. 0 means no ramp.

    Returns:
        The value of the waveform at ``x``, in ``[-1, 1]``.
    """
    return (
        _ramp(x, omega, ramp_periods)
        * (2.0 / math.pi)
        * math.asin(math.sin(_phase(x, omega, phase, chirp_rate)))
    )


@register_track("sawtooth")
def sawtooth(
    x: float,
    *,
    omega: Positive,
    phase: float = 0.0,
    chirp_rate: float = 0.0,
    ramp_periods: float = 0.0,
) -> float:
    """
    Return a bipolar sawtooth in ``[-1, 1]`` over each period.

    The wave is discontinuous.

    Args:
        x: The clock: the physical time or the accepted-step counter, as the ``time`` of
            the track chooses.
        omega: The angular frequency, in radians per unit of the clock.
        phase: The phase offset, in radians.
        chirp_rate: The linear rate of change of the angular frequency, in radians per
            unit of the clock squared.
        ramp_periods: The number of periods of ``omega`` over which the cosine ramp-in
            rises from 0 to 1. 0 means no ramp.

    Returns:
        The value of the waveform at ``x``, in ``[-1, 1]``.
    """
    cycle = (_phase(x, omega, phase, chirp_rate) / (2.0 * math.pi) + 0.5) % 1.0
    return _ramp(x, omega, ramp_periods) * (2.0 * cycle - 1.0)


@register_track("ricker")
def ricker(x: float, *, frequency: Positive, delay: float | None = None) -> float:
    """
    Return the Ricker wavelet ``(1 - 2 a^2) exp(-a^2)``.

    The argument is ``a = pi f (x - delay)``, with ``f`` the ``frequency``.
    ``frequency`` is the peak frequency in cycles per unit of the clock, not an angular
    frequency. The wavelet peaks at ``delay``. It starts near zero and has no ramp.

    Args:
        x: The clock: the physical time or the accepted-step counter, as the ``time`` of
            the track chooses.
        frequency: The peak frequency ``f``, in cycles per unit of the clock.
        delay: The clock of the peak. ``None`` means ``1.5 / frequency``.

    Returns:
        The value of the wavelet at ``x``.
    """
    peak = 1.5 / frequency if delay is None else delay
    a = math.pi * frequency * (x - peak)
    return (1.0 - 2.0 * a * a) * math.exp(-a * a)

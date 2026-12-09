# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
r"""
Slope limiters for the piecewise-linear profile of a cell in a MUSCL reconstruction.

The finite-volume reconstruction, the grid transfer and the AMR hierarchy all import the
limiters, so they sit in ``neurde.utils``. The reconstruction schemes
(:class:`~neurde.solver.finite_volume.reconstruction.schemes.SlopeReconstruction`) use them as the
nonlinear shock-capturing slopes of the profile of a cell. The grid transfer
(:func:`~neurde.grid.transfer.prolong`) uses them for the slope of the children that a
coarse cell is interpolated to.

The DUGKS face pass moves the limited slope to the half-step departure point of
[@Kallikounis2022, Eq. 47]:

    \bar{phi}^+(x', t_n) = \bar{phi}^+(x_j, t_n) + (x' - x_j) . sigma(x_j, t_n)

where ``sigma`` is the limited slope that this file produces. The paper uses Van Leer
([@vanLeer1977]) and minmod ([@Roe1986]) for the hard cases. MC ([@vanLeer1977]) and
superbee ([@Roe1986]) are standard alternatives. The file includes them for experimentation.

A limiter takes two adjacent finite-volume differences ``a = q_j - q_{j-1}`` and
``b = q_{j+1} - q_j``. It returns a single second-order slope that collapses to zero
near extrema. The classical forms are:

* minmod: sign(a) * min(|a|, |b|) when a*b > 0, else 0 (most diffusive).
* van_leer: 2 a b / (a + b) when a*b > 0, else 0 (smooth).
* mc: sign-preserving min of centred (a+b)/2 and 2*min(|a|,|b|).
* superbee: the maximum of two minmod variants (least diffusive).

The paper mapping is [@Kallikounis2022, Eq. 47].

:class:`CentralSlope` is not a limiter. It is the slope of the parabola through three
cells, second order at an extremum where every limiter is zero. It is not registered. A
MUSCL face with it is Fromm's scheme, which is not monotone. An interpolation that
bounds its own children (``prolong``) takes it.

A limiter is a subclass of :class:`SlopeLimiter` that ``@register_limiter(name)``
registers in ``LIMITER_CLASSES``. A project adds one the same way. The name then selects
it in :func:`build_limiter` and as a slope reconstruction of the finite-volume solver.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import torch

from neurde.config.plugins import load_external_plugins
from neurde.utils.tensor import dtype_eps
from neurde.utils.validate import require_choice

Tensor = torch.Tensor


def minmod(a: Tensor, b: Tensor) -> Tensor:
    """
    Return the smaller of two values in magnitude where they agree in sign.

    Where the signs differ, the result is zero.

    Args:
        a: First difference.
        b: Second difference, same shape as *a*.

    Returns:
        The limited slope, same shape as *a*.
    """
    return torch.where(
        a * b > 0.0,
        torch.sign(a) * torch.minimum(a.abs(), b.abs()),
        torch.zeros_like(a),
    )


class SlopeLimiter:
    """
    The base class of the 1D slope limiters of the MUSCL reconstruction.

    Attributes:
        name: The key of the limiter in ``LIMITER_CLASSES``. The base class has
            ``base``.
    """

    name = "base"

    def limit(self, a: Tensor, b: Tensor) -> Tensor:
        """
        Combine the left and right finite differences into a single limited slope.

        Subclasses override it. See the module docstring for the forms.

        Args:
            a: The left finite difference ``q_j - q_{j-1}``.
            b: The right finite difference ``q_{j+1} - q_j``, same shape as *a*.

        Returns:
            The limited slope, same shape as *a*.

        Raises:
            NotImplementedError: Always, in the base class.
        """
        raise NotImplementedError


LIMITER_CLASSES: dict[str, type[SlopeLimiter]] = {}
"""The registered limiters by name, filled by :func:`register_limiter`."""


def register_limiter[T: type[SlopeLimiter]](name: str) -> Callable[[T], T]:
    """
    Register a slope-limiter class under *name*.

    The decorator accepts a second registration of the same class. It raises
    ``ValueError`` when another class holds the name and ``TypeError`` when the object is
    not a :class:`SlopeLimiter` subclass. A registered limiter is a name of
    :func:`build_limiter`, and so a slope reconstruction of the finite-volume solver.

    Args:
        name: The name that a config uses to select the limiter.

    Returns:
        A class decorator that registers the class and returns it.
    """

    def decorator(cls: T) -> T:
        if not (isinstance(cls, type) and issubclass(cls, SlopeLimiter)):
            raise TypeError(
                f"limiter {name!r} must be a SlopeLimiter subclass: {cls!r}"
            )
        existing = LIMITER_CLASSES.get(name)
        if existing is not None and existing is not cls:
            raise ValueError(
                f"Limiter {name!r} is already registered to "
                f"{existing.__module__}.{existing.__qualname__}; cannot register "
                f"{cls.__module__}.{cls.__qualname__}."
            )
        LIMITER_CLASSES[name] = cls
        return cls

    return decorator


@register_limiter("minmod")
@dataclass(frozen=True)
class MinmodLimiter(SlopeLimiter):
    """
    The minmod limiter, the most diffusive monotone slope.

    The paper uses it for the hard cases ([@Kallikounis2022, Sec. III B 3]). The limiter
    is that of [@Roe1986].

    Args:
        name: The key in ``LIMITER_CLASSES``. Default ``minmod``.
    """

    name: str = "minmod"

    def limit(self, a: Tensor, b: Tensor) -> Tensor:
        """
        Return the minmod slope of two differences.

        Args:
            a: The left finite difference.
            b: The right finite difference, same shape as *a*.

        Returns:
            The smaller magnitude with the common sign. Opposite signs give zero, so an
            extremum is first order.
        """
        # The smaller magnitude with the common sign; opposite signs give a zero slope
        # (an extremum is first order).
        return minmod(a, b)


@register_limiter("van_leer")
@dataclass(frozen=True)
class VanLeerLimiter(SlopeLimiter):
    """
    The Van Leer harmonic-mean limiter.

    The limiter is that of [@vanLeer1977], which [@Kallikounis2022, Sec. III B 3] cites.

    Args:
        name: The key in ``LIMITER_CLASSES``. Default ``van_leer``.
    """

    name: str = "van_leer"

    def limit(self, a: Tensor, b: Tensor) -> Tensor:
        """
        Return the harmonic mean of two differences that agree in sign.

        Args:
            a: The left finite difference.
            b: The right finite difference, same shape as *a*.

        Returns:
            The slope ``2 a b / (a + b)``. It is zero where ``a b`` is not positive or
            ``|a + b|`` is not above the machine epsilon of the dtype.
        """
        ab = a * b
        denom = a + b
        return torch.where(
            (ab > 0) & (denom.abs() > dtype_eps(a)),
            2.0 * ab / denom,
            torch.zeros_like(a),
        )


@register_limiter("mc")
@dataclass(frozen=True)
class MCLimiter(SlopeLimiter):
    """
    The monotonized-central limiter ([@vanLeer1977]).

    It is a sharper alternative to ``van_leer`` that still preserves the TVD property.

    Args:
        name: The key in ``LIMITER_CLASSES``. Default ``mc``.
    """

    name: str = "mc"

    def limit(self, a: Tensor, b: Tensor) -> Tensor:
        """
        Return the monotonized-central slope of two differences.

        Args:
            a: The left finite difference.
            b: The right finite difference, same shape as *a*.

        Returns:
            The centred difference ``(a + b) / 2``, capped in magnitude by twice either
            difference. It is zero where the signs differ.
        """
        same_sign = (a * b) > 0
        centered = 0.5 * (a + b)
        # Pick the centred difference, but cap by twice either one-sided diff.
        limited = torch.sign(centered) * torch.minimum(
            centered.abs(),
            torch.minimum(2.0 * a.abs(), 2.0 * b.abs()),
        )
        return torch.where(same_sign, limited, torch.zeros_like(a))


@register_limiter("superbee")
@dataclass(frozen=True)
class SuperbeeLimiter(SlopeLimiter):
    """
    The superbee limiter ([@Roe1986]), the least diffusive TVD slope.

    [@Kallikounis2022] does not use it directly. The file includes it for experimentation.

    Args:
        name: The key in ``LIMITER_CLASSES``. Default ``superbee``.
    """

    name: str = "superbee"

    def limit(self, a: Tensor, b: Tensor) -> Tensor:
        """
        Return the superbee slope of two differences.

        Args:
            a: The left finite difference.
            b: The right finite difference, same shape as *a*.

        Returns:
            The sign of *a* times the maximum of ``min(2|a|, |b|)`` and
            ``min(|a|, 2|b|)``. It is zero where the signs differ.
        """
        same_sign = (a * b) > 0
        # Maximum of two minmod-style choices: (2|a|, |b|) and (|a|, 2|b|).
        limited = torch.maximum(
            torch.minimum(2.0 * a.abs(), b.abs()),
            torch.minimum(a.abs(), 2.0 * b.abs()),
        )
        return torch.where(same_sign, torch.sign(a) * limited, torch.zeros_like(a))


@register_limiter("sweby")
@dataclass(frozen=True)
class SwebyLimiter(SlopeLimiter):
    """
    The Sweby beta-family limiter.

    It interpolates minmod (``beta=1``) and superbee (``beta=2``). It is compressive for
    ``beta > 1`` without the full anti-diffusion of superbee. The file includes it for
    contact-sharpening experimentation.

    Args:
        name: The key in ``LIMITER_CLASSES``. Default ``sweby``.
        beta: The compression parameter. Default 1.5.
    """

    name: str = "sweby"
    beta: float = 1.5

    def limit(self, a: Tensor, b: Tensor) -> Tensor:
        """
        Return the Sweby slope of two differences.

        Args:
            a: The left finite difference.
            b: The right finite difference, same shape as *a*.

        Returns:
            The sign of *a* times the maximum of ``min(beta |a|, |b|)`` and
            ``min(|a|, beta |b|)``. It is zero where the signs differ.
        """
        same_sign = (a * b) > 0
        limited = torch.maximum(
            torch.minimum(self.beta * a.abs(), b.abs()),
            torch.minimum(a.abs(), self.beta * b.abs()),
        )
        return torch.where(same_sign, torch.sign(a) * limited, torch.zeros_like(a))


@dataclass(frozen=True)
class CentralSlope(SlopeLimiter):
    """
    The unlimited slope that is the mean of the two differences.

    It is exact at a smooth extremum.

    Args:
        name: The key of the slope. Default ``central``. ``LIMITER_CLASSES`` does not
            register it.
    """

    name: str = "central"

    def limit(self, a: Tensor, b: Tensor) -> Tensor:
        """
        Return the mean of two differences.

        Args:
            a: The left finite difference.
            b: The right finite difference, same shape as *a*.

        Returns:
            The slope ``(a + b) / 2``.
        """
        return 0.5 * (a + b)


MINMOD = MinmodLimiter()
CENTRAL = CentralSlope()
"""The stateless limiters that a caller takes without building one."""


def build_limiter(limiter: str | SlopeLimiter) -> SlopeLimiter:
    """
    Resolve a limiter name or a limiter instance into a limiter object.

    A name is a key of ``LIMITER_CLASSES``, such as ``minmod`` or ``van_leer``. The
    function loads the external plugins first, so a limiter of a project is a name. An
    unknown name raises the ``ValueError`` of
    :func:`~neurde.utils.validate.require_choice`, which lists the registered names.

    Args:
        limiter: The limiter name, or an existing :class:`SlopeLimiter`.

    Returns:
        The instance itself, or a new instance of the named limiter class.
    """
    if isinstance(limiter, SlopeLimiter):
        return limiter
    load_external_plugins()
    require_choice("limiter", limiter, LIMITER_CLASSES)
    return LIMITER_CLASSES[limiter]()

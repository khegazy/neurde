# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The reconstructions of a finite-volume transport, and the registry that names them.

The finite-volume transports import :func:`build_reconstruction` and :class:`Reconstruction`. This
is the one file that names a scheme. The files of the profile, the stencils, the TENO
polynomial and the THINC step do not know a scheme name.

A :class:`Reconstruction` reads the averages of the ``2 radius + 1`` cells along an axis,
centred on the donor cell. It returns the
:class:`~neurde.solver.finite_volume.reconstruction.profile.Profile` of the cell. What the transport
does with the profile is its own. The DUGKS face step reads the value at the departure
point. The semi-Lagrangian step reads the integral over the interval that a
characteristic sweeps. The cells are tensors of one shape. So a reconstruction is
elementwise over every face, every node and every population at once, along any axis, in
any dimension. Nothing in it knows a lattice, a frame or a scheme.

=============  ======  ===========================================================
name           radius  profile
=============  ======  ===========================================================
minmod ...     1       the average and a limited slope (the MUSCL of the DUGKS paper)
parabolic3     1       the parabola through three cells, not limited
teno<K>        K // 2  the TENO polynomial of degree K - 1 through K cells (``teno5``, ``teno6``,
                       ...: any ``K >= 5``), of order K inside the whole cell
teno<K>thinc   K // 2  ``teno<K>`` with a tanh step (THINC) in the cells that hold a discontinuity
                       (``teno6thinc``, ...), which the transport finds from the observables
mp<K>          K // 2  the polynomial of degree K - 1 through K cells (odd ``K >= 5``: ``mp5``,
                       ``mp7``, ...) with its values at the faces held by the MP constraint
=============  ======  ===========================================================

An ``mp<K>`` profile is the polynomial through the cells, with the value at each face held
by the MP constraint (:mod:`neurde.solver.finite_volume.reconstruction.monotone`). A TENO scheme has
the polynomial of the stencils that it keeps as its profile
(:mod:`neurde.solver.finite_volume.reconstruction.teno`).
"""

from __future__ import annotations

import re
from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass

import torch

from neurde.config.plugins import load_external_plugins
from neurde.solver.finite_volume.reconstruction.monotone import (
    MIN_POINTS as MP_MIN_POINTS,
)
from neurde.solver.finite_volume.reconstruction.monotone import monotone_profile
from neurde.solver.finite_volume.reconstruction.profile import Profile
from neurde.solver.finite_volume.reconstruction.stencils import MIN_POINTS
from neurde.solver.finite_volume.reconstruction.teno import teno_profile, window_radius
from neurde.solver.finite_volume.reconstruction.thinc import (
    THINC_REACH,
    THINC_STEEPNESS,
    discontinuity_field,
    thinc_profile,
)
from neurde.utils.limiters import (
    LIMITER_CLASSES,
    SlopeLimiter,
    build_limiter,
)

Tensor = torch.Tensor


@dataclass(frozen=True)
class Reconstruction(ABC):
    """
    The profile of a cell from the averages of the cells along an axis.

    Args:
        name: The name of the scheme, as :func:`build_reconstruction` takes it.
        radius: The number of cells on each side of the donor that :meth:`profile` reads.
    """

    name: str
    radius: int

    @abstractmethod
    def profile(self, cells: Sequence[Tensor]) -> Profile:
        """
        Build the profile of the middle of *cells*.

        Args:
            cells: The ``2 radius + 1`` cell averages in order along the axis, tensors of one
                shape.

        Returns:
            The profile of the middle cell.
        """

    def flagged_profile(self, cells: Sequence[Tensor], flag: Tensor | None) -> Profile:
        """
        Build the profile of the middle of *cells*, with a flag for a discontinuity.

        A :class:`ThincReconstruction` steps where the flag is true. The other schemes ignore it.

        Args:
            cells: The ``2 radius + 1`` cell averages in order along the axis, tensors of one
                shape.
            flag: Whether the cell holds a discontinuity, a boolean mask, or ``None`` for no
                flag.

        Returns:
            The profile of the middle cell.
        """
        return self.profile(cells)

    def check(self, cells: Sequence[Tensor]) -> None:
        """
        Refuse a window that is not ``2 radius + 1`` cells.

        Args:
            cells: The window of cell averages.

        Raises:
            ValueError: If the window has another number of cells.
        """
        if len(cells) != 2 * self.radius + 1:
            raise ValueError(
                f"{self.name} reads {2 * self.radius + 1} cells, got {len(cells)}"
            )


@dataclass(frozen=True)
class SlopeReconstruction(Reconstruction):
    """
    The average of the cell and a slope that *limiter* limits.

    The limiter acts on the two differences to the neighbours. The profile is piecewise
    linear and second order. It is the MUSCL of the DUGKS paper.

    Args:
        name: The name of the scheme, the name of its limiter.
        radius: The number of cells on each side of the donor, 1.
        limiter: The slope limiter.
    """

    limiter: SlopeLimiter

    def profile(self, cells: Sequence[Tensor]) -> Profile:
        """
        Build the profile of the middle of three cells.

        Args:
            cells: The three cell averages in order along the axis, tensors of one shape.

        Returns:
            The profile with the limited slope.
        """
        self.check(cells)
        behind, mean, ahead = cells
        return Profile(mean, self.limiter.limit(mean - behind, ahead - mean))


@dataclass(frozen=True)
class Parabolic3(Reconstruction):
    """
    The parabola through the averages of three cells.

    The profile is third order and has no limiting at all. It rings at a jump. It is the
    semi-Lagrangian step of the K3 kernel of the paper.
    """

    def profile(self, cells: Sequence[Tensor]) -> Profile:
        """
        Build the profile of the middle of three cells.

        Args:
            cells: The three cell averages in order along the axis, tensors of one shape.

        Returns:
            The parabola through the three averages.
        """
        self.check(cells)
        behind, mean, ahead = cells
        return Profile(
            mean, 0.5 * (ahead - behind), 0.5 * (ahead - 2.0 * mean + behind)
        )


@dataclass(frozen=True)
class MonotoneReconstruction(Reconstruction):
    """
    The polynomial through *points* cells with MP-limited face values.

    The MP constraint holds its face values.

    Args:
        name: The name of the scheme, ``mp<points>``.
        radius: The number of cells on each side of the donor, ``points // 2``.
        points: The number of cells, odd.
    """

    points: int

    def profile(self, cells: Sequence[Tensor]) -> Profile:
        """
        Build the MP profile of the middle of *cells*.

        Args:
            cells: The ``points`` cell averages in order along the axis, tensors of one shape.

        Returns:
            The MP profile of the middle cell.
        """
        self.check(cells)
        return monotone_profile(cells, self.points)


def monotone_reconstruction(points: int) -> MonotoneReconstruction:
    """
    Build the MP reconstruction of *points* cells.

    Args:
        points: The number of cells, odd and at least five.

    Returns:
        The reconstruction.

    Raises:
        ValueError: If ``points`` is even or below five.
    """
    if points < MP_MIN_POINTS or points % 2 == 0:
        raise ValueError(
            f"an MP scheme has an odd number of points, at least {MP_MIN_POINTS}, "
            f"got {points}"
        )
    return MonotoneReconstruction(f"mp{points}", points // 2, points)


@dataclass(frozen=True)
class TenoReconstruction(Reconstruction):
    """
    The TENO profile through *points* cells, of any order.

    Args:
        name: The name of the scheme, ``teno<points>``.
        radius: The number of cells on each side of the donor.
        points: The number of cells, at least five.
    """

    points: int

    def profile(self, cells: Sequence[Tensor]) -> Profile:
        """
        Build the TENO profile of the middle of *cells*.

        Args:
            cells: The ``points`` cell averages in order along the axis, tensors of one shape.

        Returns:
            The TENO profile of the middle cell.
        """
        self.check(cells)
        return teno_profile(cells, self.points)


@dataclass(frozen=True)
class ThincReconstruction(Reconstruction):
    """
    TENO with a tanh step in the cells that hold a discontinuity.

    The step is that of :mod:`neurde.solver.finite_volume.reconstruction.thinc`. The transport
    finds the cells that hold a discontinuity once for each cell. It uses the observables of
    the gas, the density and the pressure (:meth:`discontinuities`). It hands them to
    :meth:`flagged_profile`, for every population alike. A population is no characteristic
    variable, and the criterion on each of them costs ten TENO selections for each cell and
    population. :meth:`profile` is the polynomial where no cell holds a discontinuity.

    Args:
        name: The name of the scheme, ``teno<points>thinc``.
        radius: The number of cells on each side of the donor.
        points: The number of cells of the TENO scheme, at least five.
        steepness: The steepness ``beta`` of the tanh step.
    """

    points: int
    steepness: float = THINC_STEEPNESS

    @property
    def detection_radius(self) -> int:
        """The cells on either side that the criterion reads of the observables."""
        return self.radius + THINC_REACH

    def profile(self, cells: Sequence[Tensor]) -> Profile:
        """
        Build the TENO profile of the middle of *cells*, with no step.

        Args:
            cells: The ``points`` cell averages in order along the axis, tensors of one shape.

        Returns:
            The TENO profile of the middle cell.
        """
        self.check(cells)
        return teno_profile(cells, self.points)

    def flagged_profile(self, cells: Sequence[Tensor], flag: Tensor | None) -> Profile:
        """
        Build the TENO-THINC profile of the middle of *cells*.

        Args:
            cells: The ``points`` cell averages in order along the axis, tensors of one shape.
            flag: Whether the cell holds a discontinuity, a boolean mask. With ``None`` the
                profile is the TENO profile with no step.

        Returns:
            The profile of the middle cell, with a tanh step where the flag is true.
        """
        if flag is None:
            return self.profile(cells)
        self.check(cells)
        return thinc_profile(cells, flag, self.points, self.steepness)

    def discontinuities(
        self, values: Tensor, axis: int, *, periodic: bool, range_dims: tuple[int, ...]
    ) -> Tensor:
        """
        Find the cells of *values* that hold a discontinuity along *axis*.

        Args:
            values: The field to test, such as the density or the pressure.
            axis: The axis along which to test.
            periodic: Whether the axis is periodic.
            range_dims: The dimensions over which the range of the field is taken.

        Returns:
            A boolean mask of the shape of *values*.
        """
        return discontinuity_field(
            values, axis, periodic=periodic, points=self.points, range_dims=range_dims
        )


def teno_reconstruction(points: int) -> TenoReconstruction:
    """
    Build the TENO reconstruction of *points* cells.

    Args:
        points: The number of cells, at least five.

    Returns:
        The reconstruction.

    Raises:
        ValueError: If ``points`` is below five.
    """
    if points < MIN_POINTS:
        raise ValueError(
            f"a TENO scheme has at least {MIN_POINTS} points, got {points}"
        )
    return TenoReconstruction(f"teno{points}", window_radius(points), points)


def thinc_reconstruction(points: int) -> ThincReconstruction:
    """
    Build the TENO-THINC reconstruction of *points* cells.

    Args:
        points: The number of cells, at least five.

    Returns:
        The reconstruction.

    Raises:
        ValueError: If ``points`` is below five.
    """
    if points < MIN_POINTS:
        raise ValueError(
            f"a TENO scheme has at least {MIN_POINTS} points, got {points}"
        )
    return ThincReconstruction(f"teno{points}thinc", window_radius(points), points)


RECONSTRUCTIONS: dict[str, Reconstruction] = {}
"""
The registered schemes by name, filled by :func:`register_reconstruction`.

The limiters are not in it. A name of ``LIMITER_CLASSES`` is a slope reconstruction that
:func:`build_reconstruction` builds when it is asked, so a limiter that a project registers
later is a scheme too. A scheme of this table wins over a limiter of the same name.
"""


def register_reconstruction[R: Reconstruction](name: str, reconstruction: R) -> R:
    """
    Register a reconstruction under *name*.

    A second registration of the same object is accepted. A scheme that a project adds is a :class:`Reconstruction` that its code builds and
    registers. A limiter needs no registration here: ``register_limiter`` makes it a
    slope reconstruction.

    Args:
        name: The name that a config uses to select the scheme.
        reconstruction: The scheme, whose ``name`` is *name*.

    Returns:
        *reconstruction*, so that a module can bind it as it registers it.

    Raises:
        TypeError: If the object is no :class:`Reconstruction`.
        ValueError: If another reconstruction holds the name, or the reconstruction has
            another ``name``.
    """
    if not isinstance(reconstruction, Reconstruction):
        raise TypeError(
            f"reconstruction {name!r} must be a Reconstruction: {reconstruction!r}"
        )
    if reconstruction.name != name:
        raise ValueError(
            f"reconstruction {name!r} must carry its own name, not "
            f"{reconstruction.name!r}"
        )
    existing = RECONSTRUCTIONS.get(name)
    if existing is not None and existing is not reconstruction:
        raise ValueError(
            f"Reconstruction {name!r} is already registered to {existing!r}; cannot "
            f"register {reconstruction!r}."
        )
    RECONSTRUCTIONS[name] = reconstruction
    return reconstruction


for _scheme in (
    Parabolic3("parabolic3", 1),
    *(monotone_reconstruction(points) for points in (5, 7, 9)),
    *(teno_reconstruction(points) for points in range(MIN_POINTS, 9)),
    *(thinc_reconstruction(points) for points in (5, 6, 8)),
):
    register_reconstruction(_scheme.name, _scheme)


def build_reconstruction(name: str) -> Reconstruction:
    """
    Build the reconstruction called *name*.

    The names are the registered schemes (``parabolic3``, ``mp5``, ``mp7``, ``mp9``,
    ``teno5`` to ``teno8`` and ``teno5thinc``, ``teno6thinc`` and ``teno8thinc``, and
    what a project registers) and the limiters, each a slope reconstruction. The form
    ``teno<K>``, ``teno<K>thinc`` or ``mp<K>`` builds a scheme of ``K`` cells for any
    valid ``K``. The external plugins load first.

    Args:
        name: The name of the scheme, such as ``van_leer``, ``mp5`` or ``teno5``.

    Returns:
        The reconstruction.

    Raises:
        ValueError: If the name is none of these. The message lists the registered
            names.
    """
    load_external_plugins()
    if name in RECONSTRUCTIONS:
        return RECONSTRUCTIONS[name]
    if name in LIMITER_CLASSES:
        return SlopeReconstruction(name, 1, build_limiter(name))
    if found := re.fullmatch(r"(teno|mp)(\d+)(thinc)?", name):
        builders = {
            ("teno", None): teno_reconstruction,
            ("teno", "thinc"): thinc_reconstruction,
            ("mp", None): monotone_reconstruction,
        }
        if (found[1], found[3]) in builders:
            return builders[found[1], found[3]](int(found[2]))
    raise ValueError(
        f"reconstruction must be one of {sorted([*RECONSTRUCTIONS, *LIMITER_CLASSES])} "
        f"or a form teno<K>, teno<K>thinc or mp<K>; got {name!r}"
    )

# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Carry multipole mass and force sources on the population of a physics.

The acoustic and the weakly compressible physics each have one isothermal population
``F`` whose moments are the density and the momentum. [@Xiao2025] gives the
population source terms for a mass source ``q`` and a force ``F``. The module
:mod:`neurde.solver.lbm.forcing.multipole` applies them. They also give the observables that go
with the terms:

    rho = sum f + q/2,    u = (sum f c + F/2) / sum f           ([@Xiao2025, Eqs. 17-18]),

so that ``rho u = sum f c + (q u + F)/2`` ([@Xiao2025, Eq. 16]). ``F`` is the whole momentum source. It
holds the dipole force and the quadrupole term ``G = d_i B_i + sum_{j != i} d_j b_i``
([@Xiao2025, Eq. 20]).

:class:`MultipoleSourceTarget` is a physics that takes the sources. The functions here handle the sources and touch nothing
else. They never read a population. The one thing they ask of the solver is a spatial
derivative, which is a property of the grid and its boundaries.

The forcing law gives the continuum fields ``mass``, ``momentum`` and ``momentum_flux``.
:func:`write_multipole_sources` turns them into the two fields that the population
carries, ``q`` and ``F_src = F + G``. It writes both to the ``forcing`` partition, where the
LBM application reads them for the population terms. :func:`multipole_source` hands them to
the ``moment_source`` of the physics. The LBM adds their half step to the moments it
receives. That is the way the LBM steps a source. The closure of the physics
(``get_observables``, the velocity and the equation of state) does not know it.

The module is separate from both physics, because the acoustic and the weakly compressible
physics share the functions and neither imports the other.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import TYPE_CHECKING, override

import torch
from torch import Tensor

from neurde.fields.variables.spec import VariableSpec, forcing_field
from neurde.physics_schemes.base.moment_source import MomentSource
from neurde.physics_schemes.base.physics import BasePhysics
from neurde.physics_schemes.base.physics_parameters import BasePhysicsParameters
from neurde.units.dimension import (
    FORCE_DENSITY,
    LENGTH,
    MASS_SOURCE,
    STRESS_SOURCE,
    UnitDimension,
)

if TYPE_CHECKING:
    from neurde.fields import Fields


MULTIPOLE_SOURCE_KEYS = frozenset({"mass", "momentum", "momentum_flux"})
"""The continuum sources a multipole physics takes from the forcing law."""

type SpatialDerivative = Callable[[Tensor, int], Tensor]
"""
``derivative(field, axis)``: the central difference of a ``(B, C, *grid)`` field along
one spatial axis, in lattice units.

What the differences do at a domain edge (wrap on a periodic axis, one-sided on an open
one) is the solver's to say.
"""


def quadrupole_force(
    b_src: Tensor, b_lat: Tensor, *, derivative: SpatialDerivative
) -> Tensor:
    """
    Return the momentum source ``G`` of the quadrupoles.

    The source is ``G_i = d_i B_i + sum_{j != i} d_j b_i``.

    The formula is [@Xiao2025, Eq. 20].

    Args:
        b_src: The longitudinal quadrupole amplitudes ``B_i``, shape ``(B, D, *grid)``.
        b_lat: The lateral quadrupole amplitudes ``b_i``, shape ``(B, D, *grid)``.
        derivative: The central difference along one spatial axis, in lattice units.

    Returns:
        The force ``G`` with the shape of ``b_src``.
    """
    D = b_src.shape[1]
    components = []
    for i in range(D):
        force = derivative(b_src[:, i : i + 1], i)
        for j in range(D):
            if j != i:
                force = force + derivative(b_lat[:, i : i + 1], j)
        components.append(force)
    return torch.cat(components, dim=1)


def multipole_variables(D: int, owner: str) -> tuple[VariableSpec, ...]:
    """
    Return the variable specs of the sources on the grid.

    :func:`write_multipole_sources` writes these variables.

    Args:
        D: The number of spatial dimensions.
        owner: The name of the physics that owns the variables.

    Returns:
        The scalar mass source ``q`` and the vector momentum source ``F_src``, both in the
        ``forcing`` partition, with their dimensions.
    """
    return (
        forcing_field("q", D, owner=owner, dimension=MASS_SOURCE),
        forcing_field("F_src", D, owner=owner, vector=True, dimension=FORCE_DENSITY),
    )


class MultipoleSourceTarget[PhysicsParametersT: BasePhysicsParameters](
    BasePhysics[PhysicsParametersT]
):
    """
    A physics whose population ``F`` takes mass and momentum sources.

    The physics has one isothermal population whose moments are the density and the
    momentum [@Xiao2025]. It lists this class after the base class of its chain.

    This is the one capability that carries code, and it carries only the declaration of
    the units of the multipole names. The physics adds
    :func:`~neurde.physics_schemes.common.multipole.multipole_variables` to its
    ``variables``. The half steps of the sources reach its moments through
    :func:`~neurde.physics_schemes.common.multipole.multipole_source`, which is its
    ``moment_source``. The sources reach the grid through
    :func:`~neurde.physics_schemes.common.multipole.write_multipole_sources`.
    """

    @classmethod
    @override
    def unit_dimensions(cls, D: int) -> dict[str, UnitDimension | None]:
        """
        Add the unit dimensions of the multipole names that no variable states.

        The sources are the rates of [@Xiao2025, Eqs. 19-20]. The monopole ``q`` is a
        mass-density rate. The dipole ``F_src`` is a force density. Their variables state
        both (:func:`multipole_variables`). ``B_src`` and ``b_src`` are the authored
        quadrupole amplitudes that the forcing law converts. They are stresses, a force
        density times a length. Only their derivative, summed into ``F_src``, is ever a
        field. The lattice step is 1, so in the lattice frame a rate is also what a step
        adds.

        The ``source_*`` names are the rest of what the forcing law converts when it
        enters the lattice frame. They give where a source sits and how wide it is, both
        lengths. The waveform, the rotation and the motion of a source are tracks, in the
        units of the case.

        Args:
            D: The spatial dimension.

        Returns:
            The dimensions of the physics, and the dimension of each multipole name that
            a variable does not state.
        """
        return {
            **super().unit_dimensions(D),
            "B_src": STRESS_SOURCE,
            "b_src": STRESS_SOURCE,
            "source_position": LENGTH,
            "source_width": LENGTH,
        }


def write_multipole_sources(
    fields: Fields,
    sources: Mapping[str, Tensor],
    *,
    derivative: SpatialDerivative,
) -> None:
    """
    Write the continuum sources of the law on the grid as two fields.

    The two fields are the ones that the population carries.

    ``q`` is the mass source as it is. ``F_src`` is the dipole force plus the quadrupole force
    ``G`` of the ``(longitudinal, lateral)`` stress pair, which takes *derivative* ([@Xiao2025, Eq. 20]).
    Both land on ``fields.forcing``. The population terms of the LBM application read them, and
    so does :func:`multipole_source`.

    Args:
        fields: The fields of the run. The function writes ``q`` and ``F_src`` to
            ``fields.forcing``.
        sources: The continuum sources of the forcing law. The keys are exactly
            ``MULTIPOLE_SOURCE_KEYS``. ``momentum_flux`` has shape ``(B, 2, D, *grid)``.
        derivative: The central difference along one spatial axis, in lattice units.

    Raises:
        NotImplementedError: If ``sources`` has a key outside ``MULTIPOLE_SOURCE_KEYS``.
        ValueError: If ``sources`` lacks a key of ``MULTIPOLE_SOURCE_KEYS``, or if
            ``momentum_flux`` does not have shape ``(B, 2, D, *grid)``.
    """
    extra = set(sources) - MULTIPOLE_SOURCE_KEYS
    if extra:
        raise NotImplementedError(
            "A multipole physics accepts only "
            f"{sorted(MULTIPOLE_SOURCE_KEYS)}; got extras {sorted(extra)}."
        )
    missing = MULTIPOLE_SOURCE_KEYS - set(sources)
    if missing:
        raise ValueError(
            "A multipole physics requires "
            f"{sorted(MULTIPOLE_SOURCE_KEYS)}; missing {sorted(missing)}."
        )
    flux = sources["momentum_flux"]
    if flux.ndim < 3 or flux.shape[1] != 2:
        raise ValueError(
            "momentum_flux must have shape (B, 2, D, *grid) "
            f"(longitudinal, lateral); got {tuple(flux.shape)}."
        )
    fields.forcing["q"] = sources["mass"]
    fields.forcing["F_src"] = sources["momentum"] + quadrupole_force(
        flux[:, 0], flux[:, 1], derivative=derivative
    )


def has_multipole_sources(fields: Fields) -> bool:
    """
    Return whether a source has been written onto *fields*.

    The observables are then shifted.

    Args:
        fields: The fields of the run.

    Returns:
        ``True`` when ``fields.forcing`` holds the mass source or the momentum source.
    """
    return "q" in fields.forcing or "F_src" in fields.forcing


def multipole_source(fields: Fields) -> MomentSource:
    """
    Return the mass and momentum sources on *fields*.

    The sources serve the ``moment_source`` of the physics.

    The physics calls this function from its
    :meth:`~neurde.physics_schemes.base.physics.BasePhysics.moment_source`. The half
    steps are [@Xiao2025, Eqs. 16-18]. They give ``rho = sum f + q / 2`` and ``rho u =
    sum f c + (q u + F) / 2``. So ``u = (sum f c + F / 2) / sum f``, and the closure's
    ``u = (rho u) / rho`` is [@Xiao2025, Eq. 18]. Neither reads a population.

    Args:
        fields: The fields of the run. The function reads the sources from ``fields.forcing``.

    Returns:
        The source. It is empty when no source has been written.
    """
    return MomentSource(mass=fields.forcing.get("q"), force=fields.forcing.get("F_src"))

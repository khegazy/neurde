# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The porous variant of a physics: what a physics adds to run in a homogenized medium.

A homogenized medium is an application of a physics, and no physics knows it. A physics that
can run in one has a *porous variant*. The variant is a class that extends the family class of
the physics. It adds the pore variables. On the lattice step it also adds the force that the
walls of the pores exert. The registry here holds the variants by the type name of the physics.

Both solvers carry the *pore variables* of [@Gusev2026]: the conserved mass per bulk volume
``eps rho`` and the pore velocity ``w = u / eps`` of the superficial velocity ``u``. A case
states its state in the superficial variables. The pore variables are those of a duct of
area ``eps``. The mass equation is exact, and the momentum flux is ``eps p I + M w w`` for the
pressure ``p`` of the fluid. The walls of the pores take the force ``p grad(eps)``.

``KineticSolver.setup_physics`` builds a variant of the physics when the case states a
``porous_medium`` (:func:`porous_family`). A physics with no variant is refused there, once.
The variants of the built-in physics are in ``neurde/porous/schemes/``. A plugin adds one with
:func:`register_porous_physics`.

The file is separate from ``neurde/physics_schemes`` because the schemes must not import it: the
dependency runs from the medium to the physics.

References:
    - [@Whitaker1969]: The volume-averaged momentum equation.
    - [@Gusev2026, Eqs. 2-4]: The pore variables.
"""

from __future__ import annotations

import abc
from collections.abc import Callable
from functools import cache
from typing import TYPE_CHECKING, Any, override

import torch

from neurde.calculators.stencil import LatticeStencil
from neurde.physics_schemes.base.physics import BasePhysics
from neurde.physics_schemes.common.capabilities import StencilReader

if TYPE_CHECKING:
    from neurde.fields import Fields
    from neurde.lattice import Lattice
    from neurde.physics_schemes.base.moment_source import MomentSource

type Tensor = torch.Tensor

POROUS_PHYSICS: dict[str, type[PorousPhysics]] = {}
"""The porous variant of each physics, by the type name that the physics registered
under."""


class PorousPhysics(abc.ABC):
    """
    The base of a porous variant: the map between the stated and the pore variables.

    A variant extends this class, then the physics, and :func:`porous_family` puts the family
    class of the solver after them. A case states the superficial density and the
    superficial velocity. The solvers carry the bulk mass and the pore velocity. The
    variant states the map.
    """

    @abc.abstractmethod
    def pore_variables(
        self,
        superficial_density: Tensor,
        superficial_velocity: Tensor,
        porosity: Tensor,
    ) -> tuple[Tensor, Tensor]:
        """
        Return the bulk mass and the pore velocity of a superficial state.

        Args:
            superficial_density: The superficial density of the state that a case states.
            superficial_velocity: The superficial velocity of that state.
            porosity: The porosity ``eps`` of the medium.

        Returns:
            The bulk mass and the pore velocity, in this order.
        """

    @abc.abstractmethod
    def dynamic_viscosity(self, intrinsic_density: Tensor) -> Tensor:
        """
        Return the dynamic viscosity of the fluid, ``rho nu``.

        The viscous force of the finite-volume step reads it
        (:class:`~neurde.porous.viscosity.PorousViscosity`).

        Args:
            intrinsic_density: The mass of the fluid per fluid volume, ``rho``, which is
                the depth in shallow water.

        Returns:
            The dynamic viscosity, in the shape of *intrinsic_density* or broadcast to it.
        """

    @abc.abstractmethod
    def superficial_variables(
        self, bulk_mass: Tensor, pore_velocity: Tensor, porosity: Tensor
    ) -> tuple[Tensor, Tensor]:
        """
        Return the inverse of :meth:`pore_variables`.

        Args:
            bulk_mass: The bulk mass of the pore state.
            pore_velocity: The pore velocity of that state.
            porosity: The porosity ``eps`` of the medium.

        Returns:
            The superficial density and the superficial velocity, in this order.
        """


class LBMPorousPhysics(PorousPhysics, BasePhysics[Any], StencilReader, abc.ABC):
    """
    What the lattice step needs of a physics in a medium: the force of the pore walls.

    The populations of the step hold the mass per bulk volume. Their equilibrium has the
    pressure ``theta M`` of a clear fluid. The momentum flux that the pore variables need is
    ``eps p``, and the walls of the pores take ``p grad(eps)``. The variant states the force
    that the populations leave out. The LBM then holds the medium at rest exactly
    (:meth:`~neurde.solver.lbm.solver.LBMSolver.build_rest_offset`).
    """

    stencil: LatticeStencil

    @override
    def setup_system_parameters(self, lattice: Lattice) -> None:
        """
        Bind the lattice and a periodic stencil.

        The observables are differenced over a periodic grid until the solver binds its stencil
        (:meth:`bind_stencil`).

        Args:
            lattice: The velocity set of the physics.
        """
        super().setup_system_parameters(lattice)
        self.stencil = LatticeStencil(
            self.context.layout, lattice, frozenset(range(lattice.D))
        )

    @override
    def bind_stencil(self, stencil: LatticeStencil) -> None:
        self.stencil = stencil

    def medium_porosity(self) -> Tensor | None:
        """
        Return the porosity of the medium on the grid of this rank.

        The result is ``None`` on the finite-volume step, whose cells and faces differ in
        shape from the grid.

        Returns:
            The porosity, or ``None``.
        """
        medium = self.context.grid.porous_medium
        if medium is None or self.solver_family != "lbm":
            return None
        return medium.porosity

    @abc.abstractmethod
    def rest_density(self) -> Tensor | float:
        """
        Return the density of the fluid at rest, the reference density of the physics.

        A medium at rest holds the mass ``eps`` times it per bulk volume.

        Returns:
            The density of the fluid at rest.
        """

    @abc.abstractmethod
    def rest_temperature(self) -> Tensor | float:
        """
        Return the temperature of the fluid at rest, the reference temperature.

        The offset of the stream builds the populations of the fluid at the rest density and
        this temperature.

        Returns:
            The temperature of the fluid at rest, in the frame of the solver.
        """

    def bind_rest(self, rest: Fields) -> None:
        """
        Learn what the medium at rest has of the terms that the lattice step adds.

        The solver calls the method once for the grid, with the carrier of the fluid at rest
        (:meth:`~neurde.solver.lbm.solver.LBMSolver.build_rest_offset`), whose populations and
        observables are those of the equilibrium. A physics whose step adds a term that does not
        vanish at rest where the mass varies holds its value at rest here, and leaves it out of
        the term. By default the physics has no such term.

        Args:
            rest: The carrier of the fluid at rest, with the equilibria of its populations.
        """

    def hold_rest(self, fields: Fields) -> None:
        """
        Leave the value at rest out of the terms that the lattice step stored.

        The solver calls the method after the equilibria of every step, when the physics has
        stored its terms (``after_equilibria``). By default the physics has no term to correct.

        Args:
            fields: The carrier, whose ``mesoscopic`` holds the terms of the physics. The
                method updates them in place.
        """

    @abc.abstractmethod
    def wall_force(self, fields: Fields, mass: Tensor) -> MomentSource:
        """
        Return the force of the walls of the pores, beyond what the populations carry.

        The force is ``p' grad(eps)``. Here ``p'`` is the pressure of the fluid in excess of
        its pressure at rest, and the force at rest is the one that the offset of the rest
        state holds. A clear fluid has none.

        Args:
            fields: The fields of the run. Their ``observables`` can hold the porosity.
            mass: The mass per bulk volume of the cells.

        Returns:
            The force as a ``MomentSource``. It is empty where the observables hold no
            porosity.
        """


def register_porous_physics[TVariant: type[PorousPhysics]](
    physics_type: str,
) -> Callable[[TVariant], TVariant]:
    """
    Register the porous variant of a physics.

    The decorator raises ``ValueError`` if the physics already has a variant.

    Args:
        physics_type: The type name that the physics registered under.

    Returns:
        The class decorator. It returns the variant.
    """

    def decorator(variant: TVariant) -> TVariant:
        if physics_type in POROUS_PHYSICS:
            raise ValueError(
                f"the {physics_type!r} physics already has the porous variant "
                f"{POROUS_PHYSICS[physics_type].__name__}"
            )
        POROUS_PHYSICS[physics_type] = variant
        return variant

    return decorator


def porous_capability(physics_class: type[BasePhysics[Any]]) -> type[PorousPhysics]:
    """
    Return the capability that a variant needs to serve the solver family of a class.

    Args:
        physics_class: The class of a physics for one solver family.

    Returns:
        :class:`LBMPorousPhysics` for the lattice step and :class:`PorousPhysics` for the
        finite-volume step.
    """
    return LBMPorousPhysics if physics_class.solver_family == "lbm" else PorousPhysics


def has_porous_family(physics_class: type[BasePhysics[Any]]) -> bool:
    """
    Tell whether a physics class has a porous variant for its solver family.

    Args:
        physics_class: The class of a physics for one solver family.

    Returns:
        Whether a variant that serves the solver family of the class is registered under its
        type name.
    """
    variant = POROUS_PHYSICS.get(physics_class.registered_name or "")
    return variant is not None and issubclass(variant, porous_capability(physics_class))


@cache
def porous_family(physics_class: type[BasePhysics[Any]]) -> type[BasePhysics[Any]]:
    """
    Return the class of a physics that runs in a medium.

    The class extends the porous variant of the physics, then *physics_class*. It has the
    name of *physics_class*.

    Args:
        physics_class: The class of a physics for one solver family.

    Returns:
        The class with the variant in front.

    Raises:
        ValueError: If the physics has no porous variant for the solver family of the class.
            The message lists the physics that have one.
    """
    if not has_porous_family(physics_class):
        capability = porous_capability(physics_class)
        served = sorted(
            name
            for name, variant in POROUS_PHYSICS.items()
            if issubclass(variant, capability)
        )
        raise ValueError(
            f"case.porous_medium: {physics_class.__name__} has no porous variant. The volume-averaged "
            "equations need the pore variables, the pressure force and the pressure of the "
            f"fluid itself of the physics. The physics that have them for the {physics_class.solver_family} "
            f"step are {served}"
        )
    return type(
        physics_class.__name__,
        (POROUS_PHYSICS[physics_class.registered_name or ""], physics_class),
        {
            "__module__": physics_class.__module__,
            "__qualname__": physics_class.__qualname__,
        },
    )

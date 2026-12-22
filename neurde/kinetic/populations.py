# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The populations that a physics advects, and what a solver calls them.

A physics advects some populations: a mass population, perhaps an energy one, and a
vector one for a magnetic field. A model declares which they are, how many components
each has, and which sums of them make the conserved fields
(:mod:`~neurde.kinetic.moments`).

The same physics is advected in more than one formulation, and each has its own
conventions. The lattice Boltzmann populations are ``F`` and ``G``, with equilibria
``Feq`` and ``Geq``. The energy population carries twice the energy density. The
finite-volume populations are ``ft`` and ``gt``, with equilibria ``feq`` and
``geq``. The population ``gt`` is the internal-energy complement of the kinetic energy
of ``ft`` ([@Kallikounis2022, Eq. 8]).

The sums that give the density, the momentum and the energy are therefore not the same
sums. Each solver family declares its own model, :class:`LBMPopulationModel` or
:class:`FiniteVolumePopulationModel`, on its own class of the physics. The two share
:class:`PopulationModel`, which holds what every reader of a population needs: the
labels, the moments and the mass.

The key of an equilibrium is not declared. It is the label with the suffix ``eq``. The
label of a finite-volume population ends in the tilde ``t`` of the transformed population, and
the tilde does not enter the key (``ft`` relaxes toward ``feq``).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Literal, TypedDict

import torch

from neurde.config.components.closure import GradClosure
from neurde.config.components.closure_base import ClosureConfig
from neurde.config.components.learned_closure import LearnedClosure
from neurde.kinetic.contracts import GradPopulationContract
from neurde.kinetic.moments import Moment, summed_moments

SolverFamily = Literal["lbm", "finite_volume"]
"""
Which formulation's populations a solver advects.

``"lbm"`` is the lattice Boltzmann ``F`` and ``G``, whose equilibria the run configures.
``"finite_volume"`` is the finite-volume ``ft`` and ``gt``, whose equilibria the physics
closes. The kind picks the family class of a physics.
"""


type Relaxes = Literal["all", "unsigned", "mass"]
"""
Which populations of a model a collision relaxes.

``"all"`` relaxes every population. ``"unsigned"`` leaves out the signed ones. A
collision that reads the velocity of a population about its zeroth moment,
``sum F c / sum F``, cannot relax a field's component or a cleaning scalar. ``"mass"``
relaxes the mass population alone.
"""


@dataclass(frozen=True, slots=True)
class Population:
    """
    One advected population.

    A ``vector`` population is vector-valued, with one component for each axis (see
    :meth:`components_in`). A magnetic field is an example. Every other population is
    scalar. A ``signed`` population has a zeroth moment of either sign, as a component
    of a field or a cleaning scalar has. A collision that reads the velocity about it
    cannot relax it (:data:`Relaxes`). A vector population is signed. The mass
    population and the energy population are neither.

    Args:
        label: The key of the population in ``fields.dists``.
        vector: Whether the population is vector-valued.
        signed: Whether the zeroth moment of the population has either sign.
        moment: The name of the method of the physics that returns a moment of this
            population at equilibrium, given the variables and the order. ``None`` when
            the physics states none.

    Raises:
        ValueError: If a vector population is not signed.
    """

    label: str
    vector: bool = field(default=False, kw_only=True)
    signed: bool = field(default=False, kw_only=True)
    moment: str | None = field(default=None, kw_only=True)

    def __post_init__(self) -> None:
        if self.vector and not self.signed:
            raise ValueError(
                f"population {self.label!r} is vector-valued, so its zeroth moment, a "
                "component of a field, has either sign: declare it signed"
            )

    @property
    def equilibrium(self) -> str:
        """The key of the equilibrium of the population: the label and ``eq``."""
        return f"{self.label}eq"

    def components_in(self, components: int) -> int:
        """
        Return the number of components of this population in a run.

        Args:
            components: The number of components of a vector field of the run
                (``SpatialGrid.components``).

        Returns:
            *components* for a vector-valued population, such as a magnetic field, and 0
            for a scalar one.
        """
        return components if self.vector else 0


@dataclass(frozen=True, slots=True)
class LBMPopulation(Population):
    """
    One population that the lattice Boltzmann solver advects.

    Args:
        label: The key of the population in ``fields.dists``.
        vector: Whether the population is vector-valued.
        signed: Whether the zeroth moment of the population has either sign.
        numeric_closures: The types of closed-form equilibria that carry the physics of
            the population, when not every closure that reads what the physics records
            does. The equilibrium of the ``F`` of MHD has the magnetic stress in its
            second moment. A hydrodynamic closure on it runs and drops the Lorentz
            force. ``None`` accepts any. A learned closure is always accepted.
    """

    numeric_closures: frozenset[str] | None = field(default=None, kw_only=True)


@dataclass(frozen=True, slots=True)
class FiniteVolumePopulation(Population):
    """
    One population that the finite-volume solver advects.

    The label ends in the tilde ``t`` of the transformed population. The equilibrium
    key drops it.

    Args:
        label: The key of the population in ``fields.dists``.
        grad_contract: The Grad moment-preservation contract that the population is
            reconstructed under
            (:class:`~neurde.kinetic.contracts.GradPopulationContract`, whose ``order``
            is the Hermite order that it keeps). The contract also names the velocity
            set that the population lives on.
        equilibrium_closure: The closed-form equilibrium component that the solver
            builds for the population. A finite-volume solver asks for equilibria cell
            by cell and face by face.
        vector: Whether the population is vector-valued.
        signed: Whether the zeroth moment of the population has either sign.

    Raises:
        ValueError: If the label does not end in ``t``.
    """

    grad_contract: GradPopulationContract = field(kw_only=True)
    equilibrium_closure: ClosureConfig = field(kw_only=True)

    def __post_init__(self) -> None:
        Population.__post_init__(self)
        if not self.label.endswith("t"):
            raise ValueError(
                f"the label of a finite-volume population ends in the tilde 't'; got "
                f"{self.label!r}"
            )

    @property
    def equilibrium(self) -> str:
        """The key of the equilibrium: the label without its tilde, and ``eq``."""
        return f"{self.label.removesuffix('t')}eq"


@dataclass(frozen=True, slots=True)
class PopulationModel[P: Population]:
    """
    The populations that one solver advects for a physics, and their moments.

    The moments are the conserved fields of the physics. Every population is the zeroth
    moment of one quantity. The sum over its nodes fixes its dimension
    (:func:`~neurde.kinetic.moments.summed_moments`). Every term of a moment names
    a population of the model. The constructor checks both.

    Args:
        populations: The advected populations.
        moments: The moments of the populations that are the conserved fields.
        mass_label: The key of the mass population. It sums to the conserved quantity
            that the physics is about: the ``density`` of a gas, or the ``height`` of a
            shallow layer.

    Raises:
        ValueError: If population or equilibrium names repeat, or if a moment sums a
            population that the model does not advect. It also raises if the mass
            population is not advected, if the mass or energy population is signed, or
            if a population is the zeroth moment of no quantity.
    """

    populations: tuple[P, ...]
    moments: tuple[Moment, ...]
    mass_label: str = field(kw_only=True)

    def __post_init__(self) -> None:
        names = [name for p in self.populations for name in (p.label, p.equilibrium)]
        if len(names) != len(set(names)):
            raise ValueError(f"population and equilibrium names repeat: {names}")
        unknown = {t.population for m in self.moments for t in m.terms} - set(
            self.labels
        )
        if unknown:
            raise ValueError(
                f"moments sum populations the model does not advect: {sorted(unknown)}"
            )
        if self.mass_label not in self.labels:
            raise ValueError(
                f"the mass population {self.mass_label!r} is not one the model advects: "
                f"{list(self.labels)}"
            )
        for label in (self.mass_label, self.energy_label):
            if label is not None and self.named(label).signed:
                raise ValueError(
                    f"population {label!r} is the mass or the energy of the model, "
                    "whose zeroth moment is not signed"
                )
        unpaired = set(self.labels) - set(summed_moments(self.moments))
        if unpaired:
            raise ValueError(
                f"populations {sorted(unpaired)} are the zeroth moment of no quantity, "
                "so they have no dimension"
            )

    @property
    def labels(self) -> tuple[str, ...]:
        """The keys of the advected populations in ``fields.dists``."""
        return tuple(p.label for p in self.populations)

    def subset(self, dists: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        """
        Return the advected populations of a carrier, by label.

        The carrier may hold more populations.

        Args:
            dists: The populations by key.

        Returns:
            The populations of ``dists`` that the model advects.
        """
        return {label: dists[label] for label in self.labels}

    @property
    def mass_observable(self) -> str:
        """The observable that the mass population sums to."""
        return summed_moments(self.moments)[self.mass_label]

    @property
    def energy_label(self) -> str | None:
        """
        The key of the energy population, or ``None``.

        The energy population is the one whose zeroth-order term makes the
        ``energy_density`` moment. No population qualifies for an isothermal physics, or
        for a kinetic energy that is summed from the second moment of the mass
        population alone.
        """
        for moment in self.moments:
            if moment.name == "energy_density":
                for term in moment.terms:
                    if term.order == 0:
                        return term.population
        return None

    @property
    def has_energy(self) -> bool:
        """Whether a declared moment is the energy density."""
        return any(m.name == "energy_density" for m in self.moments)

    def carries(self, moment: str) -> bool:
        """
        Tell whether a population is the zeroth moment of a declared moment.

        Args:
            moment: The name of the moment, as the physics declares it.

        Returns:
            ``True`` if some population is the zeroth moment of ``moment``.
        """
        return moment in summed_moments(self.moments).values()

    def carrier(self, moment: str) -> str:
        """
        Return the label of the population whose zeroth moment is a declared moment.

        A vector population holds every component of its moment.

        Args:
            moment: The name of the moment, as the physics declares it.

        Returns:
            The label of the population.

        Raises:
            KeyError: If no population is the zeroth moment of ``moment``.
        """
        for label, name in summed_moments(self.moments).items():
            if name == moment:
                return label
        raise KeyError(
            f"no population is the zeroth moment of {moment!r}; "
            f"declared: {sorted(set(summed_moments(self.moments).values()))}"
        )

    @property
    def equilibria(self) -> tuple[str, ...]:
        """The keys of the equilibria, in the order of the populations."""
        return tuple(p.equilibrium for p in self.populations)

    def vector_components(self, components: int) -> dict[str, int]:
        """
        Return the component count of each vector-valued population.

        Args:
            components: The number of components of a vector field of the run
                (``SpatialGrid.components``).

        Returns:
            The number of components of each vector-valued population, by label.
        """
        return {
            p.label: p.components_in(components) for p in self.populations if p.vector
        }

    def named(self, name: str) -> P:
        """
        Return the population whose label or equilibrium key is a given name.

        Args:
            name: A label or an equilibrium key.

        Returns:
            The population.

        Raises:
            KeyError: If no population has that label or equilibrium key.
        """
        for population in self.populations:
            if name in (population.label, population.equilibrium):
                return population
        raise KeyError(
            f"no population {name!r}; this model advects {list(self.labels)}"
        )


@dataclass(frozen=True, slots=True)
class LBMPopulationModel(PopulationModel[LBMPopulation]):
    """
    The populations that the lattice Boltzmann solver advects for a physics.

    The LBM takes its equilibrium closures from the configuration of the run.
    """

    def relaxed_by(self, relaxes: Relaxes) -> tuple[str, ...]:
        """
        Return the keys of the populations that a collision relaxes.

        Args:
            relaxes: Which populations the collision relaxes: ``"all"``, ``"unsigned"``
                or ``"mass"``.

        Returns:
            The keys. ``"all"`` gives every label. ``"unsigned"`` gives the populations
            that are not signed. ``"mass"`` gives the mass population alone.
        """
        match relaxes:
            case "all":
                return self.labels
            case "unsigned":
                return tuple(p.label for p in self.populations if not p.signed)
            case "mass":
                return (self.mass_label,)

    def refuse_foreign_equilibrium_closures(
        self, equilibrium_closures: Mapping[str, ClosureConfig]
    ) -> None:
        """
        Refuse a numeric closure for a population that names the closures it takes.

        The closures that a population takes are in :attr:`LBMPopulation.numeric_closures`.
        A learned closure is accepted for any population. A label that the model does
        not advect is skipped.

        Args:
            equilibrium_closures: The closure configs of the run, by population label.

        Raises:
            ValueError: If a numeric closure is not one that its population takes.
        """
        for label, closure in equilibrium_closures.items():
            if label not in self.labels or isinstance(closure, LearnedClosure):
                continue
            takes = self.named(label).numeric_closures
            if takes is not None and closure.type not in takes:
                raise ValueError(
                    f"the {closure.type!r} closure is not a numeric closure for "
                    f"population {label!r}, whose physics only {sorted(takes)} carries "
                    "(a learned closure is also accepted)"
                )


@dataclass(frozen=True, slots=True)
class FiniteVolumePopulationModel(PopulationModel[FiniteVolumePopulation]):
    """
    The populations that the finite-volume solver advects for a physics.

    Each population names the closed-form equilibrium component that it relaxes toward
    and the Grad contract that it is reconstructed under.

    Args:
        populations: The advected populations.
        moments: The moments of the populations that are the conserved fields.
        mass_label: The key of the mass population.
        gas_energy: Whether the energy population is a gas's. Its temperature is then
            recovered from it, its heat flux relaxes on a time of its own, and its
            capacity is ``C_v - D/2`` (the nontranslational split). A conserved scalar
            that is energy and nothing more has none of them. The linear flux population
            of a vectorial physics is such a scalar.
        min_hermite_order: The lowest Hermite order of the velocity set of the mass
            population. The heat flux of a model with an energy population is a third
            moment, which a set of order 4 resolves. A model whose equilibrium is the
            second-order Hermite expansion, as an isothermal one, is stepped on a set of
            order 3.
    """

    gas_energy: bool = True
    min_hermite_order: int = 4

    @property
    def has_gas_energy(self) -> bool:
        """Whether the model carries the energy of a gas and its split."""
        return self.has_energy and self.gas_energy

    @property
    def contracts(self) -> frozenset[GradPopulationContract]:
        """The distinct Grad contracts of the populations."""
        return frozenset(p.grad_contract for p in self.populations)

    def equilibrium_closures_under(
        self, authored: Mapping[str, ClosureConfig] | None
    ) -> dict[str, ClosureConfig]:
        """
        Return the equilibrium closure of each population under the case's closures.

        The case states ``equilibrium_closure``. A finite-volume step asks for
        equilibria cell by cell and face by face. A case may therefore state for a
        population only its own closed-form closure with its options changed, such as
        ``physics_type`` and the inputs that it reads. Another family would be the wrong
        equilibrium for the frame of the population, or an iterative solve with
        warm-start regions that the face pass has no notion of.

        Args:
            authored: The closures that the case states, by population label, or
                ``None``.

        Returns:
            The closure of each population, by label.

        Raises:
            ValueError: If the case names a label that the model does not advect, or if
                a case closure is of another type than the one of the model.
        """
        equilibrium_closures = {
            p.label: p.equilibrium_closure for p in self.populations
        }
        for label, closure in (authored or {}).items():
            if label not in equilibrium_closures:
                raise ValueError(
                    f"case.equilibrium_closure names {label!r}, which is not one of this "
                    f"model's populations {list(equilibrium_closures)}"
                )
            own = equilibrium_closures[label]
            if type(closure) is not type(own) or (
                isinstance(own, GradClosure)
                and isinstance(closure, GradClosure)
                and closure.role != own.role
            ):
                raise ValueError(
                    f"case.equilibrium_closure.{label} is a {closure.type!r} closure; the "
                    f"equilibrium population {label!r} relaxes toward in this model is "
                    f"{own.type!r}, which a case may set the options of but not replace"
                )
            equilibrium_closures[label] = closure
        return equilibrium_closures


class PopulationModels(TypedDict, total=False):
    """
    The population model of a physics for each solver family that steps it.

    A physics that a family does not step has no entry for it. The key is a
    :data:`SolverFamily`.
    """

    lbm: LBMPopulationModel
    finite_volume: FiniteVolumePopulationModel

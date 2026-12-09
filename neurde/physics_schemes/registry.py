# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The registries of the physics classes and the grid optimizers, and the lookups by name.

The file holds ``PHYSICS_REGISTRY``, ``PHYSICS_FAMILIES`` and ``GRID_OPTIMIZER_REGISTRY``,
the decorators ``@register_physics``, ``@register_physics_family`` and
``@register_grid_optimizer``, and the compose-time lookups of a physics class, its
variables, its observables and its grid optimizer.

A physics has two kinds of class. The shared class holds the equations of state, the
parameters and the units, and the registry keeps it under the type name of the physics.
The family class extends the shared class for one solver family. It declares the
populations of the family and the methods of the family's step. The registry keeps it
under the type name and the :data:`~neurde.kinetic.populations.SolverFamily`.

Each physics module imports this file to register itself. Config and data code read it
before any physics exists. It is separate from ``BasePhysics`` so that those readers need
no physics class. ``register_physics`` is in ``neurde.public``, so it stays at this path.
"""

from __future__ import annotations

from collections.abc import Callable
from functools import cache
from typing import Any, Literal, overload

from neurde.config.plugins import unknown_tag_message
from neurde.context.dimension import MAX_PHYSICS_DIMENSION
from neurde.fields.variables.spec import VariableSpec
from neurde.kinetic.populations import (
    FiniteVolumePopulationModel,
    LBMPopulationModel,
    SolverFamily,
)
from neurde.physics_schemes.base.optimize_grid import BaseGridOptimizer
from neurde.physics_schemes.base.physics import BasePhysics

# Physics classes by registered name. The registry fills at the first lookup of a physics
# class (`get_physics_class`), or at `neurde.physics_schemes.load_plugins()`.
PHYSICS_REGISTRY: dict[str, type[BasePhysics[Any]]] = {}

# Family classes by the type name of the physics and the solver family. Filled
# with the physics registry, by the modules under `neurde.solver.<family>.physics`.
PHYSICS_FAMILIES: dict[tuple[str, SolverFamily], type[BasePhysics[Any]]] = {}

# Grid optimizer classes by the registered name of their physics. Filled with the
# physics registry.
GRID_OPTIMIZER_REGISTRY: dict[str, type[BaseGridOptimizer]] = {}


def register_physics[TPhysics: type[BasePhysics[Any]]](
    name: str,
) -> Callable[[TPhysics], TPhysics]:
    """
    Register a physics class under a type name.

    The decorator raises ``TypeError`` if the class is not a subclass of ``BasePhysics``.
    It raises ``ValueError`` in three cases: ``name`` is registered to another class, the
    class does not state its ``pressure_convention``, or the class declares no recorded
    observable in ``MAX_PHYSICS_DIMENSION``.

    A class of a solver family (an extension of ``LBMPhysics`` or ``FiniteVolumePhysics``) also
    registers as the class of its family under ``name``. A plugin that tunes one built-in
    physics for one solver needs that one class.

    Args:
        name: The physics type. A case selects the physics with this name in
            ``physics.type``.

    Returns:
        The class decorator. It returns the class it registers.
    """

    def decorator(cls: TPhysics) -> TPhysics:
        if not issubclass(cls, BasePhysics):
            raise TypeError(
                f"Cannot register '{cls.__name__}': must be a subclass of BasePhysics, "
                f"got {cls.__mro__}."
            )
        existing = PHYSICS_REGISTRY.get(name)
        if existing is not None and existing is not cls:
            raise ValueError(
                f"Duplicate physics registration for '{name}': "
                f"{existing.__module__}.{existing.__name__} vs {cls.__module__}.{cls.__name__}"
            )
        if not hasattr(cls, "pressure_convention"):
            raise ValueError(
                f"Physics {cls.__name__!r} must state its pressure_convention "
                "(`PressureConvention.NONE` when it records no pressure) before "
                "registration."
            )
        if not cls.core_observables(MAX_PHYSICS_DIMENSION):
            raise ValueError(
                f"Physics {cls.__name__!r} must declare at least one recorded "
                "observable in variables() before registration."
            )
        PHYSICS_REGISTRY[name] = cls
        cls.registered_name = name
        if hasattr(cls, "solver_family"):
            PHYSICS_FAMILIES[name, cls.solver_family] = cls
        return cls

    return decorator


def register_physics_family[TPhysics: type[BasePhysics[Any]]](
    solver_family: SolverFamily, name: str | None = None
) -> Callable[[TPhysics], TPhysics]:
    """
    Register the class of a physics for one solver family with a class decorator.

    The class extends a shared class that ``@register_physics`` registered, and it
    declares its ``populations``. The decorator takes the type name from the shared
    class, or from ``name`` when the class extends the family class of another physics.

    The decorator raises ``TypeError`` if the class extends no registered physics or
    declares no ``populations``. It raises ``ValueError`` if the family class of the
    physics is another class.

    Args:
        solver_family: The solver family that steps the class: ``"lbm"`` or ``"finite_volume"``.
        name: The type name of the physics. ``None`` takes it from the class.

    Returns:
        The class decorator. It returns the class it registers.
    """

    def decorator(cls: TPhysics) -> TPhysics:
        type_name = cls.registered_name if name is None else name
        if type_name is None or type_name not in PHYSICS_REGISTRY:
            raise TypeError(
                f"Cannot register '{cls.__name__}' for {solver_family!r}: it must extend a "
                "physics class that @register_physics registered."
            )
        if not hasattr(cls, "populations"):
            raise TypeError(
                f"Cannot register '{cls.__name__}' for {solver_family!r}: it declares no "
                "`populations`."
            )
        existing = PHYSICS_FAMILIES.get((type_name, solver_family))
        if existing is not None and existing is not cls:
            raise ValueError(
                f"Duplicate {solver_family!r} physics registration for '{type_name}': "
                f"{existing.__module__}.{existing.__name__} vs "
                f"{cls.__module__}.{cls.__name__}"
            )
        PHYSICS_FAMILIES[(type_name, solver_family)] = cls
        return cls

    return decorator


def get_physics_class(physics_type: str) -> type[BasePhysics[Any]]:
    """
    Return the registered physics class for a type, after the plugins load.

    The context builder uses it for class-level dispatch before any physics instance
    exists, for example to ask a physics for its variables and unit labels.

    Args:
        physics_type: The registered name of the physics.

    Returns:
        The physics class, not an instance.

    Raises:
        KeyError: If ``physics_type`` is not registered. The message is the one that
            :func:`~neurde.physics_schemes.get_physics` gives: it lists the registered
            types and says how a plugin registers one.
    """
    from neurde.physics_schemes import load_plugins

    load_plugins()
    cls = PHYSICS_REGISTRY.get(physics_type)
    if cls is None:
        raise KeyError(
            unknown_tag_message("physics type", physics_type, PHYSICS_REGISTRY)
        )
    return cls


def get_physics_family(
    physics_type: str, solver_family: SolverFamily
) -> type[BasePhysics[Any]]:
    """
    Return the class of a physics for one solver family, after the plugins load.

    The context builder and the solvers use it for class-level dispatch before any
    physics instance exists, for example to ask a physics for its populations.

    Args:
        physics_type: The registered name of the physics.
        solver_family: The solver family: ``"lbm"`` or ``"finite_volume"``.

    Returns:
        The family class, not an instance.

    Raises:
        ValueError: If the physics declares no populations for ``solver_family``. The message
            lists the families that it does declare. An unregistered ``physics_type``
            raises ``KeyError`` first.
    """
    from neurde.physics_schemes import load_plugins

    load_plugins()
    get_physics_class(physics_type)
    cls = PHYSICS_FAMILIES.get((physics_type, solver_family))
    if cls is None:
        raise ValueError(
            f"the {physics_type!r} physics declares no {solver_family!r} populations; it "
            f"declares populations for {physics_solver_families(physics_type)}"
        )
    return cls


@overload
def get_populations(
    physics_type: str, solver_family: Literal["lbm"]
) -> LBMPopulationModel: ...


@overload
def get_populations(
    physics_type: str, solver_family: Literal["finite_volume"]
) -> FiniteVolumePopulationModel: ...


def get_populations(
    physics_type: str, solver_family: SolverFamily
) -> LBMPopulationModel | FiniteVolumePopulationModel:
    """
    Return the populations that a physics advects in a solver family.

    The lookup serves compose time and the checks of a run, where there is a case and no
    solver yet.

    Args:
        physics_type: The registered name of the physics.
        solver_family: The solver family: ``"lbm"`` or ``"finite_volume"``.

    Returns:
        The population model of the family, typed by ``solver_family``.

    Raises:
        ValueError: If the physics declares no populations for ``solver_family``.
    """
    populations = get_physics_family(physics_type, solver_family).populations
    if not isinstance(populations, LBMPopulationModel | FiniteVolumePopulationModel):
        raise ValueError(
            f"the {physics_type!r} physics declares {populations!r} for {solver_family!r}, "
            "which is neither an LBM nor a finite-volume population model"
        )
    return populations


def solver_family_of(solver_type: str) -> SolverFamily:
    """
    Name the populations that a solver type advects.

    Args:
        solver_type: The ``solver.type`` of a case.

    Returns:
        ``"finite_volume"`` for the finite-volume solver. ``"lbm"`` for every other type: the
        lattice Boltzmann solver, and the surrogate, which projects observables as the lattice
        does.
    """
    return "finite_volume" if solver_type == "finite_volume" else "lbm"


def physics_solver_families(physics_type: str) -> list[SolverFamily]:
    """
    List the solver families that step a physics, after the plugins load.

    Args:
        physics_type: The registered name of the physics.

    Returns:
        The kinds of the registered family classes of the physics, sorted.
    """
    from neurde.physics_schemes import load_plugins

    load_plugins()
    return sorted(
        solver_family
        for name, solver_family in PHYSICS_FAMILIES
        if name == physics_type
    )


def register_grid_optimizer[TGridOptimizer: BaseGridOptimizer](
    name: str,
) -> Callable[[type[TGridOptimizer]], type[TGridOptimizer]]:
    """
    Register a grid optimizer under the type name of its physics.

    The decorator sets ``physics_type`` on the optimizer class. It raises ``ValueError``
    if ``name`` is registered to another optimizer class.

    Args:
        name: The registered name of the physics that the optimizer serves.

    Returns:
        The class decorator. It returns the class it registers.
    """

    def decorator(cls: type[TGridOptimizer]) -> type[TGridOptimizer]:
        existing = GRID_OPTIMIZER_REGISTRY.get(name)
        if existing is not None and existing is not cls:
            raise ValueError(
                f"Duplicate grid optimizer registration for '{name}': "
                f"{existing.__module__}.{existing.__name__} vs "
                f"{cls.__module__}.{cls.__name__}"
            )
        cls.physics_type = name
        GRID_OPTIMIZER_REGISTRY[name] = cls
        return cls

    return decorator


def list_grid_optimizer_types() -> list[str]:
    """
    List the physics types that can derive an optimal grid, after the plugins load.

    Returns:
        The registered names in ``GRID_OPTIMIZER_REGISTRY``, sorted.
    """
    from neurde.physics_schemes import load_plugins

    load_plugins()
    return sorted(GRID_OPTIMIZER_REGISTRY.keys())


def get_grid_optimizer(physics_type: str) -> BaseGridOptimizer:
    """
    Build the grid optimizer of a physics type, after the plugins load.

    The ``optimize_grid`` preprocessing app calls it.

    Args:
        physics_type: The registered name of the physics.

    Returns:
        A new instance of the optimizer class that is registered for ``physics_type``.

    Raises:
        KeyError: If the physics has no grid optimizer. The message names the physics
            that support the derivation.
    """
    known = list_grid_optimizer_types()
    cls = GRID_OPTIMIZER_REGISTRY.get(physics_type)
    if cls is None:
        raise KeyError(
            f"Physics type '{physics_type}' has no grid optimizer; an optimal grid "
            f"can be derived for: {known}. Author the discretization directly "
            "instead."
        )
    return cls()


def get_physics_variables(physics_type: str | None, D: int) -> tuple[VariableSpec, ...]:
    """
    Look up the variables a physics declares in dimension ``D`` by its registered name.

    The lookup serves compose time, like :func:`get_physics_core_observables`. A model
    sized from the case needs the components of what the run will hold.

    Args:
        physics_type: The registered name of the physics. ``None`` or an empty name
            means no physics.
        D: The spatial dimension of the case.

    Returns:
        The variable specs of the physics. The tuple is empty if ``physics_type`` is empty
        or not registered.
    """
    if not physics_type:
        return ()
    from neurde.physics_schemes import load_plugins

    load_plugins()
    cls = PHYSICS_REGISTRY.get(physics_type)
    return () if cls is None else cls.variables(D)


@cache
def mass_observable_names() -> tuple[str, ...]:
    """
    List the names of the conserved scalar that each registered physics records.

    Examples of the names are ``density`` and ``height``. Code that holds a file or a
    dict of observables and no physics, such as a rollout reader or a dataset, takes the
    one of these names that it finds as the mass. A run reads the name of its own physics
    from :attr:`~neurde.kinetic.populations.PopulationModel.mass_observable`.

    Returns:
        The distinct names, sorted.
    """
    from neurde.physics_schemes import load_plugins

    load_plugins()
    return tuple(
        sorted({cls.populations.mass_observable for cls in PHYSICS_FAMILIES.values()})
    )


def get_physics_core_observables(physics_type: str | None, D: int) -> list[str]:
    """
    Look up the recorded observables of a physics in dimension ``D`` by its name.

    The lookup serves compose time, where there is a case and no context yet. A run reads
    ``NeurdeContext.core_observables`` instead. If the physics type is unknown, the list is
    empty and the caller resolves the observables at forward time.

    Args:
        physics_type: The registered name of the physics. ``None`` or an empty name
            means no physics.
        D: The spatial dimension of the case.

    Returns:
        The names of the recorded observables. The list is empty if ``physics_type`` is
        empty or not registered.

    Raises:
        ValueError: If the registered physics declares no recorded observable.
    """
    if not physics_type:
        return []
    # Ensure physics plugins are imported so the registry is populated.
    from neurde.physics_schemes import load_plugins

    load_plugins()
    cls = PHYSICS_REGISTRY.get(physics_type)
    if cls is None:
        return []
    names = cls.core_observables(D)
    if not names:
        raise ValueError(
            f"Registered physics {physics_type!r} has no recorded observables."
        )
    return names

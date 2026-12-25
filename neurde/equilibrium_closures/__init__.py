# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Build the equilibria that the populations of a kinetic solver relax toward.

``get_equilibrium`` builds the equilibrium of one population from its closure config.
``get_equilibriums`` builds the set of a run. The closed-form and solved
(maximum-entropy) equilibria live in ``numeric/``. The learned closure equilibria use
``LearnedEquilibrium`` in ``learned/``, with a neural method and a renormalization. Both
kinds register with ``register_equilibrium``, and ``plugins.py`` loads the built-in ones as
the package is imported. The plugins that are not Neurde's load at the first lookup. The
root finders of the closed-form equilibria and the warm starts that carry them
from one step to the next are in ``neurde.utils.newton``.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any, Never

import torch

from neurde.checkpoints.site import NO_CHECKPOINTS, CheckpointSite
from neurde.config.common.lattice import LatticeConfig
from neurde.config.components.closure_base import ClosureConfig
from neurde.config.components.learned_closure import LearnedClosure
from neurde.config.hashing import get_config_hash
from neurde.config.plugins import ensure_package_plugins, unknown_tag_message
from neurde.lattice import Lattice
from neurde.solver.base.input_spec import with_resolved_observables
from neurde.solver.base.learned import LearnedComponent
from neurde.utils.fs import PathLike

from .base_equilibrium import BaseEquilibrium, EquilibriumSet
from .registry import EQUILIBRIUM_REGISTRY, list_equilibrium_types

if TYPE_CHECKING:
    from neurde.config.components.training import ComponentTrainConfig
    from neurde.context.context import NeurdeContext
    from neurde.logging import NeurdeProcessLog
    from neurde.physics_schemes.base.physics import BasePhysics


def load_plugins() -> None:
    """
    Load the equilibrium plugins that are not Neurde's, once.

    The built-in equilibria register when the package is imported. The entry-point
    plugins and the ``plugins:`` of the project register here, as they do at every
    lookup.
    """
    ensure_package_plugins(__name__)


def _raise_unknown_equilibrium_type(col_type: str) -> Never:
    """Raise the error for a closure type that no class registers."""
    learned_types, numeric_types = list_equilibrium_types()
    raise ValueError(
        unknown_tag_message(
            "equilibrium type", col_type, [*learned_types, *numeric_types]
        )
    )


def _get_class(
    col_config: ClosureConfig, *, logger: NeurdeProcessLog
) -> type[BaseEquilibrium[Any]]:
    """Return the registered class of a closure config and log its kind."""
    load_plugins()
    col_type = col_config.type

    cls = EQUILIBRIUM_REGISTRY.get(col_type)
    if cls is None:
        _raise_unknown_equilibrium_type(col_type)
    if issubclass(cls, LearnedComponent):
        logger.info(f"Building learned closure model {col_type}")
    else:
        logger.debug(f"Building numeric equilibrium {col_type}")
    return cls


def get_equilibrium(
    config: ClosureConfig,
    population: str,
    lattice_config: LatticeConfig,
    *,
    logger: NeurdeProcessLog,
    context: NeurdeContext,
    lattice: Lattice | None = None,
    equilibrium_key: str | None = None,
    site: CheckpointSite = NO_CHECKPOINTS,
    physics: BasePhysics[Any] | None = None,
) -> BaseEquilibrium[Any]:
    """
    Build the equilibrium of one population from its closure config.

    The function first resolves ``input_observables: all`` to
    ``context.core_observables``. The ``type`` of *config* selects the registered class.
    An unknown type raises a ``ValueError`` that lists the registered types. The
    component sizes itself from ``context.grid``. A learned equilibrium keeps its
    weights in the directory of *site*, and *site* says how. A numeric equilibrium has
    no weights.

    Args:
        config: The closure config. Its ``type`` names the registered class.
        population: Label of the population the equilibrium belongs to.
        lattice_config: Config the component builds a lattice from when *lattice* is
            ``None``.
        logger: The process logger.
        context: The run's context. The equilibrium computes on its device.
        lattice: A built lattice to share. ``None`` makes the component build one from
            *lattice_config*.
        equilibrium_key: Key in ``fields.dists`` that the equilibrium writes. ``None``
            selects ``{label}eq``.
        site: Where a learned equilibrium keeps its checkpoints. The default keeps none.
        physics: The physics that states the moment methods. A learned equilibrium
            whose renormalization needs a moment refuses ``None``. A numeric one does
            not read it.

    Returns:
        The equilibrium, on the device of ``context``.
    """
    from neurde.equilibrium_closures.learned.equilibrium import LearnedEquilibrium

    config = with_resolved_observables(config, context.core_observables)
    cls = _get_class(config, logger=logger)
    if isinstance(config, LearnedClosure):
        assert issubclass(cls, LearnedEquilibrium)
        built = cls(
            population_label=population,
            model_config=config,
            lattice_config=lattice_config,
            lattice=lattice,
            logger=logger,
            context=context,
            equilibrium_key=equilibrium_key,
            site=site,
            physics=physics,
        )
    else:
        built = cls(
            population_label=population,
            model_config=config,
            lattice_config=lattice_config,
            lattice=lattice,
            logger=logger,
            context=context,
            equilibrium_key=equilibrium_key,
        )
    return built


def get_equilibriums(
    equilibrium_configs: Mapping[str, ClosureConfig],
    lattice_config: LatticeConfig,
    *,
    logger: NeurdeProcessLog,
    context: NeurdeContext,
    lattice: Lattice | None = None,
    lattices: Mapping[str, Lattice] | None = None,
    equilibrium_keys: Mapping[str, str] | None = None,
    site: CheckpointSite = NO_CHECKPOINTS,
    physics: BasePhysics[Any] | None = None,
) -> EquilibriumSet:
    """
    Build the equilibria of all the closure configs of a run.

    Each equilibrium is built as :func:`get_equilibrium` builds one. Each keeps its
    checkpoints in a directory of its own below *site*, named for its population.

    Args:
        equilibrium_configs: The closure config of each population, by population label.
        lattice_config: Config of the lattice that the populations share.
        logger: The process logger.
        context: The run's context. Every equilibrium computes on its device.
        lattice: The lattice that the populations share. ``None`` makes each component
            build one from *lattice_config*.
        lattices: Lattices of the populations that have a set of their own, by label.
            The other populations use *lattice*.
        equilibrium_keys: Key in ``fields.dists`` of each population whose equilibrium
            is not ``{label}eq``, by label.
        site: The checkpoint site. Each equilibrium takes a child of it named for its
            population.
        physics: The physics, as in :func:`get_equilibrium`.

    Returns:
        The equilibria, in order of the sorted population labels.
    """
    return EquilibriumSet(
        {
            name: get_equilibrium(
                config,
                name,
                lattice_config,
                logger=logger,
                context=context,
                lattice=(lattices or {}).get(name, lattice),
                equilibrium_key=(equilibrium_keys or {}).get(name),
                site=site.child(name),
                physics=physics,
            )
            for name, config in sorted(equilibrium_configs.items())
        }
    )


# The built-in entries register as the package is imported, so a registry that a
# caller reads is full (neurde/config/plugins.py).
from neurde.equilibrium_closures import plugins as _plugins  # noqa: E402, F401

# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Check a run against the physics and calculator registries.

The checks refuse a model that the physics of the case cannot take, and a dataset that
lacks what a collision reads. They are separate from
:mod:`neurde.config.run_models` because they need the physics registry and the
calculator registry, which lie above the config layer. The compose spine calls them
after it validates a run (:func:`~neurde.runtime.hydra.compose.run_config_of`). They are
the only place that checks these facts of a run. The library build
(:func:`neurde.build_solver`) does not, so a run that skips compose is not checked.

One check is not part of them: :func:`check_case_has_an_initializer`, which the
pre-flight app calls. It asks the loader whether the group of a simulate case registers
the initial state of the case.
"""

from __future__ import annotations

from neurde.config.collisions.learned.learned_collisions import FullyLearnedCollision
from neurde.config.run_models import NeurdeRunConfig, SolverRunConfig
from neurde.config.task_models import (
    SimulateTaskConfig,
    builds_one_component,
    rollout_dataset,
    trains_or_scores_the_collision,
)
from neurde.initialization.loader import case_initial_conditions
from neurde.normalization.normalize import data_normalization_class
from neurde.normalization.scheme import normalization_class
from neurde.physics_schemes.registry import get_populations, physics_solver_families
from neurde.solver.finite_volume.run_validation import validate_finite_volume_run
from neurde.solver.lbm.collisions import collision_class
from neurde.solver.lbm.collisions.common.learned_collision import LearnedCollision
from neurde.solver.lbm.subgrid.eddy import eddy_closure_class


def check_run_against_registries(run_cfg: SolverRunConfig) -> None:
    """
    Refuse a validated run that its physics or its dataset cannot serve.

    A finite-volume case has no lattice Boltzmann populations to check. It gets
    the finite-volume gate instead (:func:`~neurde.solver.finite_volume.run_validation.validate_finite_volume_run`).
    The stability check applies to the runs of an app, which have a task.

    Each check raises a ``ValueError`` that names the fix. The model learns a closure
    or a collision for a population that the physics does not advect. Or the dataset
    of a collision task does not load what the collision reads. Or a lattice case names an eddy
    closure that no one registered.

    Args:
        run_cfg: The validated run config.
    """
    if run_cfg.simulation.solver.type == "finite_volume":
        validate_finite_volume_run(run_cfg)
    _a_model_learns_only_what_its_physics_advects(run_cfg)
    _a_learned_collision_acts_on_the_populations_its_physics_advects(run_cfg)
    _a_lattice_run_states_a_closure_for_each_population(run_cfg)
    _each_collision_accepts_its_filter(run_cfg)
    _each_normalization_can_do_its_job(run_cfg)
    if (
        run_cfg.simulation.solver.type == "lbm"
        and run_cfg.simulation.subgrid.eddy is not None
    ):
        # the lookup refuses a name that no closure is registered under
        eddy_closure_class(run_cfg.simulation.subgrid.eddy.type)
    if isinstance(run_cfg, NeurdeRunConfig):
        _a_collision_dataset_holds_what_the_model_reads(run_cfg)


def check_case_has_an_initializer(run_cfg: NeurdeRunConfig) -> None:
    """
    Refuse a simulate run whose group registers no initial state for its case.

    A simulate run paints its initial state with the initializer that the
    ``initialize.py`` of the group registers for the case id. A run finds a missing one
    only when it starts, after the solver is built. The pre-flight check
    (:mod:`neurde.apps.check`) calls this function, so that the run fails there. The
    function asks the loader for the initializer and validates the authored
    ``initial_conditions`` block against its model, and so refuses with the message
    that the run would give. A case without a group has no ``initialize.py``, and a task
    that does not simulate paints nothing.

    Args:
        run_cfg: The validated run config.
    """
    if run_cfg.simulation.group and isinstance(run_cfg.task, SimulateTaskConfig):
        case_initial_conditions(run_cfg, None)


def _a_lattice_run_states_a_closure_for_each_population(
    run_cfg: SolverRunConfig,
) -> None:
    """
    Require a closure for each population that a lattice step relaxes.

    The step relaxes each population toward an equilibrium. A composed case has the
    closures of its presets. A case that builds in Python must state
    ``equilibrium_closure`` with one entry per population, or a model must
    supply them. A task that builds one model alone (``train_component``, and ``eval``
    of the collision) builds no step, so it is not checked.

    Args:
        run_cfg: The validated run config.

    Raises:
        ValueError: If the closures of the run miss a population of the physics.
    """
    solo = isinstance(run_cfg, NeurdeRunConfig) and builds_one_component(run_cfg.task)
    if run_cfg.simulation.solver.type != "lbm" or solo:
        return
    if "lbm" not in physics_solver_families(run_cfg.simulation.physics.type):
        return
    labels = get_populations(run_cfg.simulation.physics.type, "lbm").labels
    stated = run_cfg.equilibrium_closures or {}
    if missing := [label for label in labels if label not in stated]:
        raise ValueError(
            f"case {run_cfg.simulation.id!r} states no equilibrium closure for the populations "
            f"{missing} of {run_cfg.simulation.physics.type!r}, and the lattice Boltzmann step "
            "relaxes each population toward one. Set equilibrium_closure "
            "(config key `equilibrium_closure`) with one entry per population "
            f"{labels}, for example `equilibrium_closure: "
            f"{{{missing[0]}: polynomial}}`."
        )


def _a_model_learns_only_what_its_physics_advects(run_cfg: SolverRunConfig) -> None:
    """
    Require learned closures only for the populations the physics advects.

    Args:
        run_cfg: The validated run config.

    Raises:
        ValueError: If the model learns a closure for a population that the physics
            does not advect.
    """
    learned = run_cfg.model.equilibrium_closure if run_cfg.model else None
    if not learned or run_cfg.simulation.solver.type == "finite_volume":
        return
    populations = {*get_populations(run_cfg.simulation.physics.type, "lbm").labels}
    unknown = sorted(set(learned) - populations)
    if unknown:
        raise ValueError(
            f"the model learns closures for {unknown}, which the "
            f"{run_cfg.simulation.physics.type!r} physics does not advect "
            f"(populations {sorted(populations)})"
        )


def _a_learned_collision_acts_on_the_populations_its_physics_advects(
    run_cfg: SolverRunConfig,
) -> None:
    """
    Require a learned collision only for unsigned scalar populations it can relax.

    The case's collision relaxes the populations that the learned collision leaves
    out. When the learned collision relaxes the mass population, nothing measures the
    scale of a case collision with a method, which the populations left out would
    reuse. A learned collision of every population is not refused: the case's
    collision is then not used. The config checks the other options that a learned
    collision makes void (:class:`~neurde.config.run_models.SolverRunConfig`).

    Args:
        run_cfg: The validated run config.

    Raises:
        ValueError: If the model learns a collision for a population that is not an
            unsigned scalar. Also if the learned collision relaxes the mass population
            and leaves another to a case collision with a method.
    """
    learned = run_cfg.model.collision if run_cfg.model else None
    if (
        not isinstance(learned, FullyLearnedCollision)
        or not run_cfg.deploy
        or run_cfg.simulation.solver.type == "finite_volume"
    ):
        return
    populations = get_populations(run_cfg.simulation.physics.type, "lbm")
    unsigned = populations.relaxed_by("unsigned")
    if unknown := sorted(set(learned.populations) - set(unsigned)):
        raise ValueError(
            f"the model learns collisions for {unknown}, which the "
            f"{run_cfg.simulation.physics.type!r} physics does not advect as an unsigned "
            f"scalar population (those are {list(unsigned)})"
        )
    left_out = sorted(set(populations.labels) - set(learned.populations))
    case_collision = run_cfg.simulation.collision
    if (
        populations.mass_label in learned.populations
        and left_out
        and case_collision is not None
        and case_collision.method is not None
    ):
        raise ValueError(
            f"the learned collision relaxes {populations.mass_label} and leaves "
            f"{left_out} to the case's {case_collision.type} collision, whose "
            f"{case_collision.method!r} scale nothing would measure: name every "
            "population in model.collision.populations, or take a case collision "
            "with no method (collision=bgk/bgk)"
        )


def _each_collision_accepts_its_filter(run_cfg: SolverRunConfig) -> None:
    """
    Refuse a filter on a collision class that cannot skip a cell.

    The case's collision and the model's are both checked: a model trained alone is not
    the run's collision (``SolverRunConfig.collision``) until it is deployed. The rule is
    the class's own (``BaseCollision.check_filter``), which its constructor calls too,
    and raises a ``ValueError`` for a filter that the class refuses.

    Args:
        run_cfg: The validated run config.
    """
    blocks = (
        run_cfg.simulation.collision,
        run_cfg.model.collision if run_cfg.model else None,
    )
    for block in blocks:
        if block is not None and block.filter is not None:
            collision_class(block).check_filter(block)


def _each_normalization_can_do_its_job(run_cfg: SolverRunConfig) -> None:
    """
    Refuse a normalization scheme that the solver or the learned collision cannot use.

    A data normalization must be undone and needs no fit
    (:func:`~neurde.normalization.normalize.data_normalization_class`). A feature
    normalization of a collision that denormalizes what its network writes must hold the
    statistics of that output. The constructors make the same calls. Each raises a
    ``ValueError`` that lists the schemes that can do the job. A class that is not a
    learned collision applies no feature normalization, so its config cannot have one.

    Args:
        run_cfg: The validated run config.

    Raises:
        ValueError: If a scheme cannot do its job, or the config of a class that is not a
            learned collision has a feature normalization.
    """
    data_normalization_class(run_cfg.data_normalization)
    collision = run_cfg.model.collision if run_cfg.model else None
    features = getattr(collision, "feature_normalization", None)
    if collision is not None and features is not None:
        cls = collision_class(collision)
        if not issubclass(cls, LearnedCollision):
            raise ValueError(
                f"the config of {cls.__name__} has a feature_normalization, and only a "
                "LearnedCollision applies one: extend it, or remove the key"
            )
        normalization_class(
            features,
            separate_output=cls.denormalized_channels(collision) is not None,
        )


def _a_collision_dataset_holds_what_the_model_reads(run_cfg: NeurdeRunConfig) -> None:
    """
    Require the dataset of a collision task to hold what the model reads.

    A model reads its declared ``input_dists`` from the batch, what its calculators
    require, such as ``Feq`` for ``neq``, and the populations its filter reads. A dataset loads only the
    populations that it names. A missing one is a ``KeyError`` at the first batch,
    after the data and the model are built.

    Args:
        run_cfg: The validated run config.

    Raises:
        ValueError: If the model reads a population that the dataset does not load.
    """
    if not trains_or_scores_the_collision(run_cfg.task):
        return
    from neurde.runtime.hydra.task_recipe import collision_populations_read

    dataset = rollout_dataset(run_cfg.task)
    collision = run_cfg.collision
    # Only a learned collision declares inputs; any collision may hold a filter.
    if (
        dataset is None
        or collision is None
        or (not getattr(collision, "input_dists", None) and collision.filter is None)
    ):
        return
    populations = get_populations(run_cfg.simulation.physics.type, "lbm")
    masked = bool(run_cfg.simulation.obstacles)
    missing = collision_populations_read(collision, populations, masked=masked) - set(
        dataset.input_dists or ()
    )
    if missing:
        raise ValueError(
            f"the collision reads {sorted(missing)} from each batch, which "
            f"the dataset does not load (input_dists {dataset.input_dists}): add "
            "them to the dataset's `input_dists`"
        )

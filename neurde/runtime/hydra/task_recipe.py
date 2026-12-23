# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The task recipe step: fill ``task.train`` and ``task.eval`` from the groups of a case.

:func:`apply_task_recipe` derives the dataset field keys that the physics, the model and
the task fix. It selects the loss terms and the diagnostics whose conditions the run
meets. It adds the forecast horizons of the case.

``compose.py`` calls it as a finalize step. It is separate from ``compose.py``, which is
already long, and from ``recipe_terms.py``, which holds the choice rule and no config
objects.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from omegaconf import DictConfig, OmegaConf, open_dict
from pydantic import BaseModel

from neurde.config.collisions.common.base_collision import (
    CollisionConfigBase,
    NumericCollision,
)
from neurde.config.collisions.kbc.kbc import KBCCollision
from neurde.config.components.metric_terms import metric_term_registration
from neurde.config.components.training import SYNTHETIC_DATA_TYPE
from neurde.config.plain import to_plain_dict
from neurde.config.task_models import EVAL_TASKS, TRAIN_TASKS
from neurde.fields.variables.names import viscous_time_key
from neurde.runtime.hydra.recipe_terms import select_diagnostics, select_loss_terms

if TYPE_CHECKING:
    from neurde.kinetic.populations import LBMPopulationModel


def _resolve_closure_population(cfg: DictConfig) -> str:
    closures = OmegaConf.select(cfg, "model.equilibrium_closure")
    if not closures:
        raise ValueError(
            "train_component with target=closure trains a closure of the model: "
            "choose one with model=<name>"
        )
    keys = list(closures.keys())
    dist = OmegaConf.select(cfg, "task.population")
    if dist and dist not in keys:
        raise ValueError(
            f"train_component trains {dist!r}, which the model does not learn "
            f"(its equilibrium closures: {keys})"
        )
    if dist:
        return str(dist)
    if len(keys) == 1:
        return str(keys[0])
    raise ValueError(
        "train_component with target=closure requires task.population=... when the "
        f"model learns several populations: {keys}"
    )


def _task_label(cfg: DictConfig) -> str:
    """The label of the composed task: ``train_closure``, ``eval_solver``, ..."""
    name = cfg.task.name
    if name == "train_component":
        return f"train_{cfg.task.target}"
    if name == "eval":
        return f"eval_{cfg.task.target}"
    return str(name)


def derived_field_keys(cfg: DictConfig) -> dict[str, Any]:
    """
    Derive the dataset field keys that the physics, the model and the task fix.

    The inputs are the populations of the physics and every observable. The targets
    follow what the task trains:

    * A closure task scores the equilibrium of each closure that the model learns. For
      ``train_component`` with ``target=closure`` that is the ``task.population``.
    * A solver run scores the populations themselves where the model learns their
      collision. The closure fixes the equilibrium, and the collision fixes what departs
      from it.
    * A collision task scores the mesoscopic variables that its collision records
      (``record=True`` in its ``variables``), such as the stability scale. It reads the
      populations that its collision declares. A numeric collision, which has no
      relaxation time of its own when it runs alone, also reads the recorded viscous
      time of the mass population.

    A solver run whose learned collision is of the case's type scores its scale too. It
    scores it against the scale that the numeric method of the case recorded. A
    finite-volume (``finite_volume``) case has no populations to read, so nothing derives. A
    surrogate reads and predicts the populations that its model names, and every
    observable. A macroscopic surrogate therefore reads no population, so it trains on
    the rollout of a solver that records none.

    Args:
        cfg: The composed root config. Its ``task`` is the one being composed.

    Returns:
        The dataset keys ``conditions``, ``input_dists``, ``target_dists``,
        ``input_observables``, ``target_observables``, ``input_mesoscopic`` and
        ``target_mesoscopic``, and ``input_obstacles`` for a surrogate that reads
        obstacle fields. A component task on a case with obstacles also has
        ``target_obstacles: [fluid_mask]``, because a component has no solver to give
        the loss its fluid cells. The dict is empty for a finite-volume case.

    Raises:
        ValueError: If the model learns a closure for a population that the physics does
            not advect.
    """
    from neurde.physics_schemes.registry import get_populations

    label = _task_label(cfg)
    solver_type = OmegaConf.select(cfg, "case.solver.type", default="lbm")
    if solver_type == "finite_volume":
        return {}
    if solver_type == "surrogate":
        dists = list(OmegaConf.select(cfg, "case.solver.model.dists") or [])
        obstacles = list(OmegaConf.select(cfg, "case.solver.model.obstacles") or [])
        return {
            "conditions": [],
            "input_dists": dists,
            "target_dists": dists,
            "input_observables": "all",
            "target_observables": "all",
            "input_mesoscopic": [],
            "target_mesoscopic": [],
            **({"input_obstacles": obstacles} if obstacles else {}),
        }
    populations = get_populations(cfg.case.physics.type, "lbm")
    labels = [p.label for p in populations.populations]
    keys: dict[str, Any] = {
        "conditions": _conditions_read(cfg),
        "input_dists": labels,
        "target_dists": [populations.named(populations.mass_label).equilibrium],
        "input_observables": "all",
        "target_observables": "all",
        "input_mesoscopic": [],
        "target_mesoscopic": [],
    }
    if label in ("train_closure", "train_collision") and OmegaConf.select(
        cfg, "case.obstacles"
    ):
        keys["target_obstacles"] = ["fluid_mask"]
    if label in ("train_collision", "eval_collision"):
        collision = _scored_collision(cfg)
        keys |= {
            "target_dists": [],
            "target_observables": [],
            "target_mesoscopic": _recorded_mesoscopic(cfg, collision),
        }
        masked = bool(OmegaConf.select(cfg, "case.obstacles"))
        read = collision_populations_read(collision, populations, masked=masked)
        keys["input_dists"] = [*labels, *sorted(read - set(labels))]
        if masked:
            # The run mask of the collision (``BaseCollision.acting_cells``), which also
            # masks the metrics of an evaluation to the fluid cells.
            keys["input_obstacles"] = ["fluid_mask"]
        # A filter may compare ``time_scale``, which ``measuring`` builds from the
        # viscous time.
        if (
            isinstance(collision, NumericCollision)
            or (collision is not None and collision.filter is not None)
            or outside_reads_equilibrium(collision, masked=masked)
        ):
            # The time scale of a collision evaluated alone is read from the recorded
            # viscous time. It is to be computed from the physics
            # (`viscous_time`/`viscous_times` on the physics scheme) once a collision
            # evaluated alone holds a physics; see
            # docs/notes/issues/collision_alone_time_scale_from_the_physics.md.
            keys["input_mesoscopic"] = [viscous_time_key(populations.mass_label)]
        return keys
    if label in ("train_solver", "eval_solver") and _teaches_the_scale(cfg):
        keys["target_mesoscopic"] = ["entropic_scale"]
    learned = (
        [OmegaConf.select(cfg, "task.population")]
        if label == "train_closure"
        else list(OmegaConf.select(cfg, "model.equilibrium_closure") or ())
    )
    collided = (
        list(OmegaConf.select(cfg, "model.collision.populations") or ())
        if label in ("train_solver", "eval_solver")
        and OmegaConf.select(cfg, "model.collision.type") == "learned"
        else []
    )
    if learned or collided:
        equilibrium = {p.label: p.equilibrium for p in populations.populations}
        if unknown := [label for label in learned if label not in equilibrium]:
            raise ValueError(
                f"the model learns closures for {unknown}, which the "
                f"{cfg.case.physics.type!r} physics does not advect "
                f"(populations {labels})"
            )
        keys["target_dists"] = [
            *dict.fromkeys([*(equilibrium[label] for label in learned), *collided])
        ]
    return keys


def _conditions_read(cfg: DictConfig) -> list[str]:
    """
    The observables that the networks of the model read.

    A sample can lack some of them as a field. The dataset then supplies them from a
    parameter of the case or from a scalar that the run recorded.

    Args:
        cfg: The composed root config.

    Returns:
        The sorted observable names.
    """
    from neurde.config.components.model import ModelConfig
    from neurde.solver.base.input_spec import resolve_input_spec

    model = OmegaConf.select(cfg, "model")
    if not model:
        return []
    typed = ModelConfig.model_validate(to_plain_dict(model))
    learned: list[BaseModel] = [*(typed.equilibrium_closure or {}).values()]
    if typed.collision is not None:
        learned.append(typed.collision)
    return sorted(
        {
            label
            for config in learned
            for label in resolve_input_spec(config).input_observables
        }
    )


def _teaches_the_scale(cfg: DictConfig) -> bool:
    """
    Whether a learned collision is held to the scale in the data.

    The numeric method of the case's collision recorded that scale. A solver run
    teaches it when the model states a collision of the case's type and the case's
    collision has a method.

    Args:
        cfg: The composed root config.

    Returns:
        True if the model's collision is of the case's type and the case's has a method.
    """
    model_type = OmegaConf.select(cfg, "model.collision.type")
    return (
        model_type is not None
        and model_type == OmegaConf.select(cfg, "case.collision.type")
        and OmegaConf.select(cfg, "case.collision.method") is not None
    )


def _scored_collision(cfg: DictConfig) -> CollisionConfigBase | None:
    """
    The collision that a collision task trains or scores: the model's, else the case's.

    Args:
        cfg: The composed root config.

    Returns:
        The typed collision block, or ``None`` when neither states one.
    """
    from neurde.config.components.model import ModelConfig

    collision = OmegaConf.select(cfg, "model.collision") or OmegaConf.select(
        cfg, "case.collision"
    )
    if collision is None:
        return None
    return ModelConfig.model_validate({"collision": to_plain_dict(collision)}).collision


def _recorded_mesoscopic(
    cfg: DictConfig, collision: CollisionConfigBase | None
) -> list[str]:
    """
    The mesoscopic variables that a collision gives the carrier and a rollout records.

    They are what a collision task compares by default: the class of the collision
    declares them in its ``variables`` with ``record=True``. The command line chooses
    others with ``task.<train|eval>.dataset.target_mesoscopic=[...]``.

    Args:
        cfg: The composed root config.
        collision: The collision of the task, or ``None`` for none.

    Returns:
        The names of the variables, in the order the class declares them.

    Raises:
        ValueError: If the case has no spatial grid to count the dimensions of, or no
            collision is registered under the pair of the block.
    """
    from neurde.config.common.discretization import DiscretizationConfig
    from neurde.context.dimension import spatial_grid_dimension_from_config
    from neurde.solver.lbm.collisions import collision_class

    if collision is None:
        return []
    D = spatial_grid_dimension_from_config(
        DiscretizationConfig.model_validate(to_plain_dict(cfg.case.discretization))
    )
    if D is None:
        raise ValueError(
            "a collision task needs the spatial grid of the case to find the variables "
            "its collision records: set case.discretization.spatial.grid"
        )
    return [
        spec.name
        for spec in collision_class(collision).variables(D)
        if spec.partition == "mesoscopic" and spec.record
    ]


def outside_reads_equilibrium(
    collision: CollisionConfigBase | None, *, masked: bool
) -> bool:
    """
    Whether the cells outside the collision's acting cells read ``Feq`` and ``tau``.

    A KBC collision gives them the closed-form ``gamma``, which reads its split of the
    departure, only when some cells do not act: with a filter, or with the run mask of a
    case with obstacles. A fully learned collision, which collides them by BGK, never
    trains alone, so no collision task holds one.

    Args:
        collision: The collision of the task, or ``None`` for none.
        masked: Whether the case has obstacles, so that its batches hold the run mask.

    Returns:
        Whether the batches need the equilibrium and the viscous time.
    """
    return isinstance(collision, KBCCollision) and (
        collision.filter is not None or masked
    )


def collision_populations_read(
    collision: CollisionConfigBase | None,
    populations: LBMPopulationModel,
    *,
    masked: bool = False,
) -> set[str]:
    """
    The populations that a collision reads from each batch.

    A ``neq`` calculator of ``F`` reads ``Feq`` too. An entropy-root model reads the
    equilibrium of its first population. A filter reads the populations and equilibria
    of the physics that its ``input_dists`` name (decision 17 of the filter plan); a
    name of another partition, such as ``density``, is no population. The cells outside
    the acting cells may read the equilibrium (:func:`outside_reads_equilibrium`).

    Args:
        collision: The collision of the task, or ``None`` for none.
        populations: The populations of the physics.
        masked: Whether the case has obstacles, so that its batches hold the run mask.

    Returns:
        The population labels.
    """
    from neurde.calculators.composite import populations_read

    entries = getattr(collision, "input_dists", None) or []
    reads = populations_read(entries)
    # Only the learned entropic configs state the flag.
    if getattr(collision, "reads_equilibrium", False):
        reads.add(f"{entries[0]}eq")
    if collision is not None and collision.filter is not None:
        stored = {*populations.labels, *populations.equilibria}
        reads |= populations_read(collision.filter.input_dists) & stored
    if outside_reads_equilibrium(collision, masked=masked):
        mass = populations.named(populations.mass_label)
        reads |= {mass.label, mass.equilibrium}
    return reads


def _finish_synthetic_dataset(cfg: DictConfig) -> None:
    """
    Lay the sampling profile and the grid of the case under the synthetic stream.

    The synthetic stream is ``task.train.dataset``. The function takes the draws and the
    ``generation_mode`` from the profile and the grid as the spatial shape. It sets no
    input populations when the draws are macroscopic.
    """
    plain = to_plain_dict(cfg.task.train.dataset)
    profile = to_plain_dict(cfg.case.get("sampling") or {})
    mode = plain.setdefault("generation_mode", profile.pop("generation_mode", None))
    plain["sampling"] = {**profile, **(plain.get("sampling") or {})}
    if not plain.get("spatial_shape"):
        plain["spatial_shape"] = list(cfg.case.discretization.spatial.grid)
    if mode != "mesoscopic":
        plain["input_dists"] = []
    cfg.task.train.dataset = plain


def _run_facts(cfg: DictConfig) -> set[str]:
    """
    What the conditions of a recipe are checked against.

    These are the physics and the features of the case and the collision method of the
    model.

    Args:
        cfg: The composed root config.

    Returns:
        The ``kind:value`` facts.
    """
    facts = {f"physics:{cfg.case.physics.type}"}
    facts |= {f"feature:{tag}" for tag in cfg.case.get("features") or ()}
    method = OmegaConf.select(cfg, "model.collision.method")
    if method:
        facts.add(f"method:{method}")
    return facts


def _applicable_loss(cfg: DictConfig) -> dict[str, Any]:
    """
    The loss terms of the recipe that apply to the run.

    The facts include what the dataset supervises
    (:mod:`neurde.runtime.hydra.recipe_terms`).

    Args:
        cfg: The composed root config.

    Returns:
        The selected loss terms, by metric.
    """
    dataset = cfg.task.train.dataset
    facts = _run_facts(cfg)
    facts |= {f"targets:{name}" for name in dataset.get("target_mesoscopic") or ()}
    return select_loss_terms(
        to_plain_dict(cfg.task.train.get("loss") or {}),
        facts,
        list(dataset.get("target_dists") or ()),
    )


def _load_equilibrium_for_the_loss(cfg: DictConfig) -> None:
    """
    Add the equilibrium of the mass population to the inputs of a collision dataset.

    The mirror entropy and the scale regularizer of the loss read it from the batch. A
    model that reads it already has it. The step changes nothing when the loss holds no
    such term.

    Args:
        cfg: The composed root config, whose ``task.train`` holds the dataset and the
            selected loss. The function updates it in place.
    """
    from neurde.physics_schemes.registry import get_populations

    dataset = cfg.task.train.dataset
    reads_equilibrium = any(
        metric_term_registration(name).reads_equilibrium for name in cfg.task.train.loss
    )
    if not reads_equilibrium or not dataset.get("input_dists"):
        return
    populations = get_populations(cfg.case.physics.type, "lbm")
    equilibrium = populations.named(populations.mass_label).equilibrium
    if equilibrium not in dataset.input_dists:
        dataset.input_dists = [*dataset.input_dists, equilibrium]


def apply_task_recipe(cfg: DictConfig) -> None:
    """
    Fill ``task.train`` and ``task.eval`` with what the run fixes.

    The keys of the recipe and what the command line put there win. The function sets
    the field keys of the dataset, the loss and the diagnostics that apply, and the
    forecast horizons of the case.

    Args:
        cfg: The composed root config, which the function updates in place.
    """
    task_name = cfg.task.name
    label = _task_label(cfg)
    with open_dict(cfg):
        if task_name in TRAIN_TASKS:
            if label == "train_closure":
                cfg.task.population = _resolve_closure_population(cfg)
            cfg.task.train = OmegaConf.merge(
                {"dataset": derived_field_keys(cfg)}, cfg.task.train
            )
            if cfg.task.train.dataset.get("data_type") == SYNTHETIC_DATA_TYPE:
                _finish_synthetic_dataset(cfg)
            cfg.task.train.loss = _applicable_loss(cfg)
            if label == "train_collision":
                _load_equilibrium_for_the_loss(cfg)
        elif task_name in EVAL_TASKS:
            fixed: dict[str, Any] = {"dataset": derived_field_keys(cfg)}
            # A collision rolls nothing out: it is scored on snapshots.
            if cfg.case.get("forecast") and label != "eval_collision":
                fixed["forecast"] = to_plain_dict(cfg.case.forecast)
            body = to_plain_dict(OmegaConf.merge(fixed, cfg.task.eval))
            evaluate = body.get("evaluate")
            # A collision's snapshots are compared on what its dataset targets.
            if (
                label == "eval_collision"
                and evaluate is not None
                and evaluate.get("mesoscopic") is None
            ):
                evaluate["mesoscopic"] = body["dataset"].get("target_mesoscopic")
            terms = body.pop("diagnostics", None)
            forecast = body.get("forecast")
            # A list on the command line is the run's, whatever the recipe says.
            if terms and forecast is not None and "diagnostics" not in forecast:
                forecast["diagnostics"] = select_diagnostics(terms, _run_facts(cfg))
            cfg.task.eval = body

# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Turn the dataset block of a task into the keyword arguments of ``get_data``.

The training and evaluation contexts and the synthetic export call
:func:`enrich_dataset_kwargs`. The file is separate from ``neurde.data.loading`` because
it reads the composed run config. That config holds the case physics, lattice, paths and
IO, which the loading code does not see.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from pydantic import BaseModel

from neurde.config.components.augmentation import GeometricAugmentationConfig
from neurde.config.components.solver import SurrogateSolverConfig
from neurde.config.components.training import SYNTHETIC_DATA_TYPE, DatasetTrainConfig
from neurde.config.plain import to_plain_value
from neurde.config.run_models import NeurdeRunConfig
from neurde.config.task_models import TrainSurrogateTaskConfig
from neurde.data.augmentation import GeometricAugmentation
from neurde.io.rollout.write import resolve_configured_rollout_backend
from neurde.physics_schemes.registry import get_physics_core_observables

# What compose derives for a rollout, or the loaders read, and a synthetic stream has no use
# for: the synthetic dataset refuses a block that carries a key it does not read.
_ROLLOUT_ONLY_DATASET_KEYS = frozenset(
    {"simulation", "file_name", "model_discretization", "conditions", "shuffle"}
)
# The rollout-only fields that have a default. A synthetic block that leaves one at its
# default drops it, and one that sets it reaches the dataset, which refuses it.
_ROLLOUT_ONLY_DEFAULTED_KEYS = ("mixture", "input_history_stride")


def enrich_dataset_kwargs(
    run_cfg: NeurdeRunConfig,
    dataset: BaseModel | dict[str, Any],
) -> dict[str, Any]:
    """
    Merge the dataset block of a task with the physics and the paths of the run.

    The function drops the keys that the train and eval contexts pass to ``get_data`` by
    name. A second copy in ``**kwargs`` raises before ``get_data`` can normalize it. A
    typed block loses its ``None`` fields. The function takes the data tier from the
    case when the block has none. It adds the plain lattice and physics configs, the
    equilibria to rebuild for a rollout, the preferred rollout backend, and the input
    window of a surrogate (``solver.model.history`` frames). Synthetic data reads no
    rollout, so it gets none of the rollout additions and loses the rollout-only keys
    that the block leaves at their defaults.

    Args:
        run_cfg: Composed run config.
        dataset: Dataset block of the task, as a model or as a plain dict.

    Returns:
        The keyword arguments for ``get_data``.

    Raises:
        ValueError: If the block sets an augmentation on synthetic equilibrium data.
    """
    if isinstance(dataset, BaseModel):
        # Shallow copy: nested typed values (``model_discretization``) stay typed
        # objects, and ``get_dataset_metadata`` reads them as such.
        body = {name: value for name, value in dataset if value is not None}
    else:
        body = dict(dataset)
    # These are passed explicitly to get_data by the train/eval contexts. If they
    # also remain in **kwargs, Python raises before get_data can normalize them.
    for key in (
        "case_id",
        "model_type",
        "data_root",
        "is_train",
        "process_config",
        "forecast",
        "dtype",
        "logger",
    ):
        body.pop(key, None)
    synthetic = body.get("data_type") == SYNTHETIC_DATA_TYPE
    if not synthetic:
        tier = body.get("data_tier")
        if tier is None:
            tier = getattr(getattr(run_cfg, "simulation", None), "data_tier", None)
        if tier is not None:
            body["data_tier"] = tier
        if run_cfg.paths.dataset_path:
            body["dataset_path"] = run_cfg.paths.dataset_path
    augmentation = body.pop("augmentation", None)
    if augmentation is not None:
        if synthetic:
            raise ValueError(
                "geometric augmentation needs a rollout with a spatial layout; "
                "synthetic equilibrium data has none"
            )
        body["transform"] = GeometricAugmentation.from_run(
            run_cfg, GeometricAugmentationConfig.model_validate(augmentation)
        )
    solver = run_cfg.simulation.solver
    if (
        isinstance(run_cfg.task, TrainSurrogateTaskConfig)
        and isinstance(solver, SurrogateSolverConfig)
        and solver.model.block_size > 1
    ):
        body["step_spacing"] = solver.model.block_size
    if isinstance(solver, SurrogateSolverConfig):
        body["input_history"] = solver.model.history
    body["lattice_config"] = to_plain_value(run_cfg.simulation.lattice)
    physics = to_plain_value(run_cfg.simulation.physics)
    body["physics_config"] = physics

    if not synthetic:
        # An equilibrium the rollout did not record is a function of the observables the
        # simulation's own closure was given, so the dataset rebuilds it. A learned
        # closure's is not: its label is left out, and a rollout without it is
        # refused when it is opened.
        equilibrium_closures = (
            to_plain_value(run_cfg.simulation.equilibrium_closure) or {}
        )
        labels = {
            label
            for label in (
                *(body.get("input_dists") or []),
                *(body.get("target_dists") or []),
            )
            if label.endswith("eq")
        }
        body["equilibrium_reconstruction_configs"] = {
            label: equilibrium_closures[label.removesuffix("eq")]
            for label in sorted(labels)
            if label.removesuffix("eq") in equilibrium_closures
            and equilibrium_closures[label.removesuffix("eq")].get("type")
            != "learned_equilibrium"
        }
        if body["equilibrium_reconstruction_configs"]:
            # Learned closure presets keep ``target_observables: []``. The reconstruction
            # still needs the physics core observables from the rollout.
            from neurde.context.dimension import physics_dimension_from_case

            body["equilibrium_reconstruction_observables"] = (
                get_physics_core_observables(
                    physics["type"], physics_dimension_from_case(run_cfg.simulation)
                )
            )

    if synthetic:
        for key in _ROLLOUT_ONLY_DATASET_KEYS:
            body.pop(key, None)
        for key in _ROLLOUT_ONLY_DEFAULTED_KEYS:
            field = DatasetTrainConfig.model_fields[key]
            if body.get(key) == field.get_default(call_default_factory=True):
                body.pop(key)
        population = getattr(run_cfg.task, "population", None)
        equilibrium_closures = run_cfg.equilibrium_closures or {}
        if population and population in equilibrium_closures:
            body["learned_closure_config"] = to_plain_value(
                equilibrium_closures[population]
            )
            body["population"] = population
        from neurde.context.dimension import physics_dimension_from_case

        dim = physics_dimension_from_case(run_cfg.simulation)
        body.setdefault("spatial_shape", [1] * dim)

    if not synthetic:
        hint_raw = body.get("dataset_path") or run_cfg.paths.dataset_path
        hint_path = Path(hint_raw) if hint_raw is not None else None
        body["preferred_rollout_backend"] = resolve_configured_rollout_backend(
            run_cfg.io,
            hint_path=hint_path,
        )

    return body

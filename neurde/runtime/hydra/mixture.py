# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The check and the merge that make a run read the rollouts of several cases.

:func:`with_members` refuses a case that differs from the run in more than its physics
parameters. Then it lists the cases in the training dataset of the run as a mixture.

``compose.py`` imports it in ``compose_mixture``. The structure check is its own
concern, and ``compose.py`` is already long.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from neurde.config.components.training import DatasetTrainConfig, MixtureMember
from neurde.config.plain import to_plain_value
from neurde.config.run_models import NeurdeRunConfig
from neurde.config.task_models import (
    TrainComponentTaskConfig,
    TrainSolverTaskConfig,
    rollout_dataset,
)
from neurde.utils.dict_utils import flatten_nested_dict


def _without_recording(block: object) -> object:
    """The block without the ``output_dists`` that a model records."""
    if isinstance(block, dict):
        return {
            key: _without_recording(value)
            for key, value in block.items()
            if key != "output_dists"
        }
    return block


def _builds_a_model_per_case(run_cfg: NeurdeRunConfig) -> bool:
    """Whether the run builds a model for each case: closure or solver training."""
    task = run_cfg.task
    if isinstance(task, TrainSolverTaskConfig):
        return True
    return isinstance(task, TrainComponentTaskConfig) and task.target == "closure"


def _structure(run_cfg: NeurdeRunConfig) -> dict[str, Any]:
    """What the cases of a mixture share: the form of the problem, not its values."""
    case = run_cfg.simulation
    per_case = _builds_a_model_per_case(run_cfg)
    discretization = to_plain_value(case.discretization)
    # The cells a grid has and the steps a rollout ran are not what a model is built for.
    # The spacing and the step are.
    resolutions = {
        axis: discretization[axis]["resolution"] for axis in ("spatial", "temporal")
    }
    return (
        {name: to_plain_value(getattr(case, name)) for name in ("units", "solver")}
        # A model per case brings its own shifts and collision.
        | {
            "lattice": {
                name: value
                for name, value in to_plain_value(case.lattice).items()
                if not (per_case and name == "shifts")
            },
            "collision": None if per_case else to_plain_value(case.collision),
        }
        | {
            # What the run recorded of its closures (``output_dists``) is not what made the data.
            "equilibrium_closure": _without_recording(
                to_plain_value(case.equilibrium_closure)
            )
        }
        | {
            "resolution": resolutions,
            "physics.type": case.physics.type,
            "dtype": run_cfg.precision.dtype,
        }
    )


def with_members(
    run_cfg: NeurdeRunConfig, members: Sequence[NeurdeRunConfig]
) -> NeurdeRunConfig:
    """
    Make a run read the rollouts of its members too.

    The members are the run's other cases, composed as it is. The cases can differ in
    their physics parameters, such as a Reynolds number or an initial condition. They
    can differ in how many cells they have. They must not differ in the physics type,
    the velocity set and the solver. They must not differ in the cell size, the step,
    the units, the precision and the closures that produced the data.

    Closure pretraining and solver training build a model for each case, so their cases
    can also differ in the lattice shifts and in the collision. A collision that trains
    on its own is built once for the first case, so there they must not.

    Args:
        run_cfg: The run of the first case.
        members: The runs of the other cases.

    Returns:
        A deep copy of ``run_cfg`` that holds the members' simulations and whose training
        dataset lists them as its mixture.

    Raises:
        ValueError: If a member differs from ``run_cfg`` in what the cases must share.
            The message lists each leaf that differs. Also if the run augments its
            samples and the lattices differ.
    """
    reference = _structure(run_cfg)
    for member in members:
        a, b = flatten_nested_dict(reference), flatten_nested_dict(_structure(member))
        differences = [
            f"  {path}: {run_cfg.simulation_name} {a.get(path)!r}, {member.simulation_name} {b.get(path)!r}"
            for path in sorted(a.keys() | b.keys())
            if a.get(path) != b.get(path)
        ]
        if differences:
            raise ValueError(
                f"{member.simulation_name} cannot be mixed with {run_cfg.simulation_name}; they differ "
                "in more than their physics parameters:\n" + "\n".join(differences)
            )
    mixed = run_cfg.model_copy(deep=True)
    dataset = rollout_dataset(mixed.task)
    assert isinstance(dataset, DatasetTrainConfig)
    if dataset.augmentation is not None and any(
        member.simulation.lattice != run_cfg.simulation.lattice for member in members
    ):
        raise ValueError(
            "augmentation moves a sample on the lattice of the first case: the cases "
            "of a mixture that augments must share their lattice"
        )
    assert all(member.simulation.simulation_subdir for member in members)
    dataset.mixture = [
        MixtureMember(
            simulation=str(member.simulation.simulation_subdir),
            physics_config=to_plain_value(member.simulation.physics),
            lattice_config=to_plain_value(member.simulation.lattice),
        )
        for member in members
    ]
    mixed.other_simulations = [
        member.simulation.model_copy(deep=True) for member in members
    ]
    return mixed

# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
A collision evaluated on its own reads from the rollout what it cannot compute alone.

An eval of a collision has no grid, as its training has none, so the vorticity it reads
must be in the rollout. A numeric collision has no relaxation time of its own, so it
reads the recorded viscous time. The eval refuses a rollout that lacks either when it
opens the data, before the first score. A numeric collision loads no weights.
"""

from __future__ import annotations

from pathlib import Path

import h5py
import pytest
import torch
from neurde.data.fields_from_model import fields_from_model
from neurde.evaluation.eval_context import build_eval_context, run_eval
from neurde.fields.variables.names import viscous_time_key
from neurde.simulation.access import kinetic_solver_of
from neurde.solver.lbm.collisions.common.base_collision import BaseCollision
from tests.support.cases import compose_case
from tests.support.externals import RecordingTracker
from tests.support.rollout_files import written_rollout
from tests.support.solvers import build_solver, rollout_from_case_initialize
from tests.support.training import trainer_for

CASE = "testing/minimal_weakly"
GRID = (
    "discretization.spatial.grid=[8,8]",
    "discretization.temporal.grid=24",
)
VORTICITY = "physics.output_variables=[vorticity]"
NEWTON = (
    "+model.collision.type=entropic",
    "+model.collision.method=newton",
    "+model.collision.input_dists=[F,Feq]",
)
"""A model whose collision is the numeric Newton solve of the entropic scale."""


def _weights(tmp_path: Path) -> Path:
    """The weights of an ``entropic_deq`` that trained on a rollout with vorticity."""
    trainer, model = trainer_for(
        CASE,
        "model=entropic_deq",
        VORTICITY,
        task="train_collision",
        tmp_path=tmp_path,
    )
    trainer.train(model=model)
    path = tmp_path / "weights.pt"
    torch.save({"model": model.state_dict()}, path)
    return path


def _eval(
    tmp_path: Path, weights: Path | None, *overrides: str, data: tuple[str, ...] = ()
) -> None:
    """Evaluate a collision on the rollout under ``tmp_path``: the learned
    ``entropic_deq`` with *weights*, or what *overrides* name with ``None``."""
    learned = ["model=entropic_deq", f"weights.collision={weights}"] if weights else []
    run_cfg = compose_case(
        CASE,
        [
            f"paths.data_root={tmp_path}",
            f"paths.run_dir={tmp_path / 'eval'}",
            *learned,
            "task.eval.dataset.min_time_index=0",
            "task.eval.evaluate.times=[1]",
            *GRID,
            *overrides,
        ],
        task="eval_collision",
        data=data,
    )
    run_eval(build_eval_context(run_cfg), tracker=RecordingTracker())


def test_a_collision_that_reads_vorticity_is_refused_on_a_rollout_without_it(
    tmp_path: Path,
) -> None:
    weights = _weights(tmp_path)
    rollout = written_rollout(CASE, *GRID, tmp_path=tmp_path, steps=24)
    # Two datasets of the case lie under the root: the entry names one by its key.
    written = rollout.parents[2].relative_to(tmp_path).as_posix()

    with pytest.raises(
        ValueError,
        match=r"collision model \(entropic, entropy_root_deq\).*reads \['vorticity'\]",
    ):
        _eval(tmp_path, weights, data=(written,))


def test_a_collision_that_reads_vorticity_is_scored_on_a_rollout_that_recorded_it(
    tmp_path: Path,
) -> None:
    weights = _weights(tmp_path)

    _eval(tmp_path, weights, VORTICITY)

    assert (tmp_path / "eval" / "results" / "training").is_dir()


@pytest.mark.parametrize(
    "overrides",
    [pytest.param((), id="the_case_collision"), pytest.param(NEWTON, id="a_model")],
)
def test_a_numeric_collision_is_scored_alone_with_no_weights(
    tmp_path: Path, overrides: tuple[str, ...]
) -> None:
    """The case's collision, or a numeric `model.collision`, loads nothing and
    reproduces the scale that the run recorded: it relaxes by the recorded viscous
    time."""
    written_rollout(CASE, *GRID, tmp_path=tmp_path, steps=24)

    _eval(tmp_path, None, *overrides)

    assert not (tmp_path / "eval" / "checkpoints").exists()
    with h5py.File(tmp_path / "eval" / "results" / "evaluate" / "evaluations.h5") as f:
        pred = f["entropic_scale/pred_1"][()]
        target = f["entropic_scale/target_1"][()]
    assert pred.shape == target.shape
    assert (pred == target).all()


def test_a_numeric_collision_is_refused_on_a_rollout_without_the_viscous_time(
    tmp_path: Path,
) -> None:
    rollout = written_rollout(CASE, *GRID, tmp_path=tmp_path, steps=24)
    with h5py.File(rollout, "a") as f:
        del f[f"mesoscopic/{viscous_time_key('F')}"]

    with pytest.raises(KeyError, match=r"Unknown mesoscopic: \['viscous_time_F'\]"):
        _eval(tmp_path, None)


def test_a_pointwise_variable_that_the_collision_does_not_write_is_refused(
    tmp_path: Path,
) -> None:
    """The rollout holds `momentum_time_scale`, but the collision alone writes only its
    scale."""
    written_rollout(CASE, *GRID, tmp_path=tmp_path, steps=24)

    with pytest.raises(KeyError, match="'momentum_time_scale', which the collision"):
        _eval(
            tmp_path,
            None,
            "task.eval.dataset.target_mesoscopic=[momentum_time_scale]",
        )


def test_a_collision_evaluated_alone_takes_the_time_scale_of_the_solver_to_the_bit() -> (
    None
):
    """The case's collision, called with no population on a carrier that holds the
    viscous time that the collide step recorded and no time scale, sets the time scale
    that the solver relaxed by in that step."""
    run_cfg = compose_case(CASE, list(GRID))
    solver, discretization = build_solver(run_cfg)
    collision = kinetic_solver_of(solver).collision
    assert isinstance(collision, BaseCollision)
    seen: list[dict[str, dict[str, torch.Tensor]]] = []
    collision.register_forward_pre_hook(
        lambda _module, args, _kwargs: seen.append(
            {
                partition: {
                    name: value.clone()
                    for name, value in getattr(args[0], partition).tensors().items()
                }
                for partition in ("dists", "mesoscopic", "observables")
            }
        ),
        with_kwargs=True,
    )
    rollout_from_case_initialize(solver, run_cfg, discretization, steps=1)
    step = seen[0]
    viscous_time = viscous_time_key("F")
    alone = fields_from_model(
        collision,
        dists={name: step["dists"][name] for name in ("F", "Feq")},
        mesoscopic={viscous_time: step["mesoscopic"][viscous_time]},
        observables=step["observables"],
        units="lattice",
    )

    collision(alone)

    solved = step["mesoscopic"]["time_scale"]
    assert alone.mesoscopic["time_scale"].dtype == solved.dtype
    assert torch.equal(alone.mesoscopic["time_scale"], solved)

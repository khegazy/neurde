# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
`neurde/runtime/resume.py`: what may change between a run and its resume, and the
resolved config a run stores to be compared with.

The policy diff works on plain dicts (stored vs current config): that is its subject.
The resolved-config tests go through composed cases and the launcher.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from neurde.config.plain import to_plain_value
from neurde.config.task_models import TrainTaskConfig
from neurde.runtime.launch import announce_run_config
from neurde.runtime.resume import (
    DEFAULT_SIMULATE_POLICY,
    DEFAULT_TRAIN_POLICY,
    ResumeConfigMismatchError,
    ResumePolicy,
    assert_resume_compatible,
    diff_configs,
    effective_train_resume_policy,
    load_resolved_config,
    store_resolved_config,
)
from tests.support.cases import compose_case, compose_resumed, train_task, training_data

CYLINDER = "flow_around_objects/cylinder"
_CYLINDER_LEARNED_CLOSURE = [
    *training_data(CYLINDER),
    "task=train_closure",
    "model=learned_closure_mlp_g",
    "task.population=G",
]


def _train_solver(**train: object) -> dict[str, object]:
    return {
        "simulation": {"id": "cylinder"},
        "task": {"name": "train_solver", "train": train},
    }


def _train_learned_closure(**train: object) -> dict[str, object]:
    return {
        "simulation": {"id": "cylinder"},
        "task": {"name": "train_closure", "population": "G", "train": train},
    }


_COOLDOWN = {
    "type": "cooldown",
    "cooldown_fraction": 1.0,
    "cooldown_from_step": 5904,
    "cooldown_to_step": 6946,
}
_FIXED_WARMUP = {"type": "fixed_warmup", "warmup_steps": 1000}


@pytest.mark.parametrize(
    ("stored", "current"),
    [
        pytest.param(
            _train_solver(loop={"N_epochs": 100}),
            _train_solver(loop={"N_epochs": 200}),
            id="train_epochs",
        ),
        pytest.param(
            {
                **_train_solver(
                    from_checkpoint=None,
                    resume_scheduler=True,
                    resume_tracker=True,
                    resume_gradient_clipper=True,
                    optimizer={"type": "AdamW", "lr": 1.0e-3},
                ),
                "weights": {
                    "solver": "/tier-256/checkpoints/train/_save-optimal_step-3500.pt"
                },
            },
            _train_solver(
                resume_gradient_clipper=False,
                optimizer={"type": "AdamW", "lr": 5.0e-4},
            ),
            id="warm_start_flags_weights_and_optimizer",
        ),
        pytest.param(
            _train_learned_closure(scheduler=_FIXED_WARMUP),
            _train_learned_closure(scheduler=_COOLDOWN, resume_scheduler=False),
            id="scheduler_change_without_resuming_the_scheduler",
        ),
    ],
)
def test_an_allowed_override_is_a_difference_the_policy_lets_through(
    stored: dict[str, object], current: dict[str, object]
) -> None:
    assert diff_configs(stored, current)
    policy = effective_train_resume_policy(current)
    assert assert_resume_compatible(stored, current, policy) == []


def test_invariant_solver_mismatch_raises() -> None:
    stored = {"simulation": {"solver": {"type": "lbm"}}}
    current = {"simulation": {"solver": {"type": "finite_volume"}}}
    with pytest.raises(ResumeConfigMismatchError):
        assert_resume_compatible(stored, current, DEFAULT_TRAIN_POLICY)


def test_boundary_conditions_enrichment_is_not_invariant() -> None:
    stored = _train_learned_closure(dataset={"batch_size": 32}, loss={"mse": {}})
    current = _train_learned_closure(dataset={"batch_size": 32}, loss={"mse": {}})
    stored["simulation"] = {
        "id": "cylinder",
        "boundary_conditions": {"x": {"low": {"type": "inlet"}}},
    }
    current["simulation"] = {
        "id": "cylinder",
        "boundary_conditions": {"x": {"high": {"type": "inlet"}}},
    }
    warnings = assert_resume_compatible(stored, current, DEFAULT_TRAIN_POLICY)
    assert any("boundary_conditions" in item for item in warnings)


def test_scheduler_change_is_blocked_while_the_scheduler_is_resumed() -> None:
    stored = _train_learned_closure(scheduler=_FIXED_WARMUP, resume_scheduler=True)
    current = _train_learned_closure(scheduler=_COOLDOWN, resume_scheduler=True)
    with pytest.raises(ResumeConfigMismatchError, match="cooldown_fraction"):
        assert_resume_compatible(
            stored, current, effective_train_resume_policy(current)
        )


def _store_run(run_dir: Path, *overrides: str) -> None:
    """Leave in *run_dir* the resolved config of CYLINDER's `train_closure` run."""
    run_cfg = compose_case(CYLINDER, [*overrides], task="train_closure")
    store_resolved_config(run_dir, to_plain_value(run_cfg))


def test_a_stored_config_is_the_first_launches_and_loads_as_written(
    tmp_path: Path,
) -> None:
    store_resolved_config(tmp_path, {"launch": {"seed": 1}})
    store_resolved_config(tmp_path, {"launch": {"seed": 2}})
    assert load_resolved_config(tmp_path) == {"launch": {"seed": 1}}


def test_a_run_without_a_stored_config_cannot_be_resumed(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="launched before"):
        load_resolved_config(tmp_path)
    with pytest.raises(FileNotFoundError, match="launched before"):
        compose_resumed(
            CYLINDER,
            ["task.population=G", f"paths.resume_from={tmp_path.as_posix()}"],
        )


@pytest.mark.parametrize(
    ("case", "task"),
    [
        (CYLINDER, "train_closure"),
        (CYLINDER, "eval_solver"),
        ("sod/default", "simulate"),
    ],
)
def test_a_composed_run_is_what_its_stored_config_loads_as(
    tmp_path: Path, case: str, task: str
) -> None:
    """Enums, tuples and paths of the validated run are written as plain YAML."""
    run_cfg = compose_case(case, task=task)
    store_resolved_config(tmp_path, to_plain_value(run_cfg))
    assert load_resolved_config(tmp_path) == to_plain_value(run_cfg)


def test_the_launch_announce_stores_the_runs_config_in_its_run_dir(
    tmp_path: Path,
) -> None:
    run_cfg = compose_case(CYLINDER, [f"paths.run_dir={tmp_path.as_posix()}"])
    announce_run_config(run_cfg)
    assert load_resolved_config(tmp_path)["simulation"]["id"] == run_cfg.simulation.id


def test_a_resume_of_the_same_launch_is_compatible(tmp_path: Path) -> None:
    _store_run(tmp_path)
    run_cfg = compose_resumed(
        CYLINDER,
        ["task.population=G", f"paths.resume_from={tmp_path.as_posix()}"],
    )
    assert Path(str(run_cfg.paths.run_dir)) == tmp_path.resolve()


def test_a_resume_under_another_architecture_is_refused(tmp_path: Path) -> None:
    _store_run(tmp_path, "model.equilibrium_closure.G.method.coeff_layers=[4,64,64]")
    with pytest.raises(ResumeConfigMismatchError, match="coeff_layers"):
        compose_resumed(
            CYLINDER,
            ["task.population=G", f"paths.resume_from={tmp_path.as_posix()}"],
        )


def test_a_resume_may_continue_the_run_for_longer(tmp_path: Path) -> None:
    _store_run(tmp_path, "task.train.loop.max_steps=100")
    run_cfg = compose_resumed(
        CYLINDER,
        [
            "task.population=G",
            "task.train.loop.max_steps=200",
            f"paths.resume_from={tmp_path.as_posix()}",
        ],
    )
    assert isinstance(run_cfg.task, TrainTaskConfig)
    assert train_task(run_cfg).train.loop.max_steps == 200


def test_cooldown_branch_keeps_own_run_dir(tmp_path: Path) -> None:
    seed_hydra = tmp_path / "seed" / "hydra" / "job_seed"
    milestone = seed_hydra / "checkpoints" / "train" / "_save-milestone_step-5904.pt"
    milestone.parent.mkdir(parents=True)
    milestone.write_bytes(b"")
    cool_run_dir = (tmp_path / "w128" / "cooldown" / "b1e16").as_posix()

    run_cfg = compose_resumed(
        CYLINDER,
        [
            "task.population=G",
            f"paths.run_dir={cool_run_dir}",
            "scheduler=cooldown",
            "scheduler.cooldown_from_step=5904",
            "scheduler.cooldown_to_step=6946",
            "task.train.loop.max_steps=6946",
            "task.train.resume_scheduler=false",
            "task.train.resume_tracker=false",
            f"task.train.from_checkpoint={milestone.as_posix()}",
        ],
    )

    assert run_cfg.paths.resume_from is None
    assert cool_run_dir in str(run_cfg.paths.run_dir)
    assert seed_hydra.as_posix() not in str(run_cfg.paths.run_dir)


@pytest.mark.parametrize(
    "policy",
    [DEFAULT_TRAIN_POLICY, DEFAULT_SIMULATE_POLICY],
    ids=["train", "simulate"],
)
def test_resume_refuses_a_different_precision(policy: ResumePolicy) -> None:
    """The precision a checkpoint was written in is invariant; the device is not."""
    with pytest.raises(ResumeConfigMismatchError, match="precision.dtype"):
        assert_resume_compatible(
            {"precision": {"dtype": "float64"}},
            {"precision": {"dtype": "float32"}},
            policy,
        )
    assert not assert_resume_compatible(
        {"launch": {"device": "cpu"}}, {"launch": {"device": "cuda"}}, policy
    )

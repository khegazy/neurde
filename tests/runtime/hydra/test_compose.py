# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
`neurde/runtime/hydra/compose.py`: what the compose pipeline leaves of a CLI override, a
preset choice or a case block.

The subject is the wiring: that an override or a group choice lands on the typed field
that reads it, and that finalizing is a function of the composed config. Values of the
shipped YAML are not pinned.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import pytest
from neurde.config.components.learned_closure import MLPMethodConfig
from neurde.config.run_models import NeurdeRunConfig
from neurde.config.task_models import rollout_dataset, task_label
from neurde.runtime.hydra.compose import (
    compose_run_config,
)
from tests.support.assertions import narrow, present
from tests.support.cases import compose_case, learned_closure, train_task

Reader = Callable[[NeurdeRunConfig], object]

CYLINDER = "flow_around_objects/cylinder"
TGV = "taylor_green_vortex/Re-50k_Ma-1en1"

TASK_SMOKE = [
    ("testing/minimal", "simulate"),
    ("testing/minimal_weakly_optimal", "optimize_grid"),
    ("testing/minimal", "train_solver"),
    ("testing/minimal", "train_closure"),
    (CYLINDER, "simulate"),
    (CYLINDER, "train_solver"),
    (CYLINDER, "train_closure"),
    (CYLINDER, "eval_solver"),
    (TGV, "train_solver"),
    (TGV, "eval_solver"),
]


@pytest.mark.parametrize(("case", "task"), TASK_SMOKE)
def test_a_case_composes_for_every_task_kind(case: str, task: str) -> None:
    run_cfg = compose_case(case, task=task)
    assert run_cfg.case_path == case
    assert task_label(run_cfg.task) == task


DOUBLY_PERIODIC = "doubly_periodic/shear_layer"


@pytest.mark.parametrize("task", ["train_collision", "eval_collision"])
def test_a_collision_task_refuses_a_dataset_that_leaves_out_what_the_model_reads(
    task: str,
) -> None:
    """The model declares `F` and a `neq` of it (which reads `Feq`); a dataset that
    loads `F` alone would fail at the first batch, after everything is built."""
    section = "train" if task == "train_collision" else "eval"

    with pytest.raises(ValueError, match=r"reads \['Feq'\]"):
        compose_case(
            DOUBLY_PERIODIC,
            ["model=entropic_deq_fneq", f"task.{section}.dataset.input_dists=[F]"],
            task=task,
        )


@pytest.mark.parametrize("task", ["train_collision", "eval_collision"])
def test_a_collision_task_composes_when_the_dataset_loads_what_the_model_reads(
    task: str,
) -> None:
    run_cfg = compose_case(DOUBLY_PERIODIC, ["model=entropic_deq_fneq"], task=task)

    assert task_label(run_cfg.task) == task


# ------------------------- an override reaches the field that reads it ------------------------- #


@pytest.mark.parametrize(
    ("task", "overrides", "read", "expected"),
    [
        pytest.param(
            "simulate",
            ["case.discretization.temporal.grid=100"],
            lambda run_cfg: run_cfg.case.discretization.temporal.grid,
            100,
            id="case_discretization",
        ),
        pytest.param(
            "train_solver",
            ["task.train.dataset.batch_size=7"],
            lambda run_cfg: train_task(run_cfg).train.dataset.batch_size,
            7,
            id="dataset_batch_size",
        ),
        pytest.param(
            "train_solver",
            ["task.train.dataset.n_targets=5"],
            lambda run_cfg: train_task(run_cfg).train.dataset.n_targets,
            5,
            id="dataset_n_targets",
        ),
        pytest.param(
            "train_solver",
            ["task.train.dataset.temporal_sampling=linear"],
            lambda run_cfg: train_task(run_cfg).train.dataset.temporal_sampling,
            "linear",
            id="dataset_temporal_sampling",
        ),
        pytest.param(
            "train_solver",
            ["optimizer.type=Lion", "optimizer.lr=2.0e-4"],
            lambda run_cfg: (
                train_task(run_cfg).train.optimizer.type,
                train_task(run_cfg).train.optimizer.lr,
            ),
            ("Lion", 2.0e-4),
            id="optimizer_inline",
        ),
        pytest.param(
            "train_solver",
            [
                "scheduler.type=CosineAnnealingLR",
                "scheduler.T_max=12",
                "scheduler.eta_min=1.0e-6",
            ],
            lambda run_cfg: (
                train_task(run_cfg).train.scheduler.type,
                getattr(train_task(run_cfg).train.scheduler, "T_max"),
                getattr(train_task(run_cfg).train.scheduler, "eta_min"),
            ),
            ("CosineAnnealingLR", 12, 1.0e-6),
            id="scheduler_inline",
        ),
        pytest.param(
            "train_solver",
            ["task.train.loop.max_steps=25"],
            lambda run_cfg: train_task(run_cfg).train.loop.max_steps,
            25,
            id="train_loop",
        ),
        pytest.param(
            "train_solver",
            ["runtime_logging.every_n=5"],
            lambda run_cfg: run_cfg.runtime_logging.every_n,
            5,
            id="logging_cadence",
        ),
        pytest.param(
            "train_solver",
            ["launch.compile=true"],
            lambda run_cfg: run_cfg.launch.compile,
            True,
            id="launch",
        ),
        pytest.param(
            "train_solver",
            ["io.backend=adios2"],
            lambda run_cfg: run_cfg.io.backend,
            "adios2",
            id="io_backend",
        ),
        pytest.param(
            "train_solver",
            ["domain_decomposition.enabled=true"],
            lambda run_cfg: run_cfg.domain_decomposition.enabled,
            True,
            id="domain_decomposition",
        ),
        pytest.param(
            "train_solver",
            ["distributed=torchrun"],
            lambda run_cfg: run_cfg.distributed.is_distributed,
            True,
            id="distributed_group",
        ),
        pytest.param(
            "train_solver",
            ["paths.data_root=./tmp_data", "paths.run_dir=./tmp_run"],
            lambda run_cfg: (run_cfg.paths.data_root, run_cfg.paths.run_dir),
            (Path("./tmp_data"), Path("./tmp_run")),
            id="paths",
        ),
    ],
)
def test_a_cli_override_reaches_the_typed_field_that_reads_it(
    task: str,
    overrides: list[str],
    read: Reader,
    expected: object,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # A relative data root is made where the test runs.
    monkeypatch.chdir(tmp_path)
    run_cfg = compose_case("testing/minimal", overrides, task=task)
    assert read(run_cfg) == expected


def test_a_deferred_case_override_reaches_the_learned_closure() -> None:
    layers = {
        "coeff_layers": [4, 16, 32, 32, 32, 16],
        "basis_layers": [2, 16, 32, 32, 32, 16],
    }
    run_cfg = compose_case(
        CYLINDER,
        [
            "task.population=G",
            *(
                f"model.equilibrium_closure.G.method.{key}={value}".replace(" ", "")
                for key, value in layers.items()
            ),
        ],
        task="train_closure",
    )
    method = narrow(learned_closure(run_cfg, "G").method, MLPMethodConfig)
    assert method.coeff_layers == layers["coeff_layers"]
    assert method.basis_layers == layers["basis_layers"]


@pytest.mark.parametrize("task", ["train_collision", "eval_collision"])
def test_a_command_line_override_of_the_dataset_reaches_it(task: str) -> None:
    section = "train" if task == "train_collision" else "eval"
    run_cfg = compose_case(
        DOUBLY_PERIODIC, [f"task.{section}.dataset.min_time_index=7"], task=task
    )

    dataset = rollout_dataset(run_cfg.task)
    assert dataset is not None
    assert dataset.min_time_index == 7


def test_top_level_checkpoint_cli_override_is_rejected() -> None:
    with pytest.raises(ValueError):
        compose_case(CYLINDER, ["task.train.checkpoint_every=5"], task="train_solver")


# ------------------------------ a group choice is promoted ------------------------------ #


@pytest.mark.parametrize(
    ("preset", "expected_type"), [("muon", "Muon"), ("lion", "Lion")]
)
def test_an_optimizer_group_choice_is_promoted_into_the_train_config(
    preset: str, expected_type: str
) -> None:
    run_cfg = compose_case(
        "testing/minimal", [f"optimizer={preset}"], task="train_solver"
    )
    assert train_task(run_cfg).train.optimizer.type == expected_type


@pytest.mark.parametrize(
    ("preset", "expected_type"),
    [
        ("cosine_annealing", "CosineAnnealingLR"),
        ("rex", "REXScheduler"),
        ("onecycle_lr", "OneCycleLR"),
        ("fixed_warmup", "fixed_warmup"),
        ("cooldown", "cooldown"),
    ],
)
def test_a_scheduler_group_choice_is_promoted_into_the_train_config(
    preset: str, expected_type: str
) -> None:
    run_cfg = compose_case(
        "testing/minimal", [f"scheduler={preset}"], task="train_solver"
    )
    assert train_task(run_cfg).train.scheduler.type == expected_type


def test_a_gradient_clipping_choice_and_its_overrides_are_promoted() -> None:
    run_cfg = compose_case(
        CYLINDER,
        [
            "gradient_clipping=adaptive",
            "gradient_clipping.warmup_steps=7",
            "gradient_clipping.max_grad_norm=1.5",
        ],
        task="train_solver",
    )
    clipping = train_task(run_cfg).train.gradient_clipping
    assert present(clipping).enabled is True
    assert present(clipping).warmup_steps == 7
    assert present(clipping).max_grad_norm == 1.5


def test_an_augmentation_choice_and_its_overrides_are_promoted_to_the_dataset() -> None:
    run_cfg = compose_case(
        TGV,
        ["augmentation=geometric", "augmentation.flip=false"],
        task="train_solver",
    )

    augmentation = train_task(run_cfg).train.dataset.augmentation
    assert present(augmentation).flip is False
    assert (
        present(augmentation).translate is True
        and present(augmentation).permute is True
    )


def test_no_augmentation_is_the_default() -> None:
    run_cfg = compose_case(TGV, task="train_solver")

    assert train_task(run_cfg).train.dataset.augmentation is None


@pytest.mark.parametrize("tier", [16, 64, 128])
def test_data_tier_sets_the_dataset_spatial_resolution(tier: int) -> None:
    run_cfg = compose_case(TGV, [f"data_tier={tier}"], task="train_solver")
    assert run_cfg.case.data_tier == tier
    assert train_task(run_cfg).train.dataset.spatial_resolution == [tier, tier]
    assert train_task(run_cfg).train.dataset.data_tier == tier
    assert train_task(run_cfg).train.dataset.file_name is None


# ----------------------------- case blocks merged onto the root ----------------------------- #


@pytest.mark.parametrize(
    "spelling",
    ["io.save_results=false", "case.io.save_results=false"],
    ids=["root_override", "case_io_override"],
)
def test_a_save_results_false_survives_the_case_io_merge(spelling: str) -> None:
    """
    Root ``io.save_results=false`` is not clobbered by the case's ``io`` block, and the
    ``case.io.*`` spelling reaches the root.

    Composed without the suite's own
    ``io.save_results=false``, which would hide a clobber.
    """
    run_cfg = compose_run_config(["case=sod/default", "task=simulate", spelling])
    assert run_cfg.io.save_results is False


def test_compose_folds_obstacle_drive_onto_top_level_runtime_control() -> None:
    run_cfg = compose_case("motion/cylinder_radius_ramp")
    assert run_cfg.runtime_control is not None
    targets = [binding.target for binding in run_cfg.runtime_control.bindings]
    assert "geometry.body.params.radius" in targets


def test_a_case_with_a_drive_block_takes_a_unit_override() -> None:
    """A `++case.*` override makes compose finalize twice; the drive folds once."""
    run_cfg = compose_case("motion/cylinder_radius_ramp", ["++case.units=lattice"])
    targets = [binding.target for binding in present(run_cfg.runtime_control).bindings]
    assert targets.count("geometry.body.params.radius") == 1


@pytest.mark.parametrize(
    ("case", "override", "track", "field", "value"),
    [
        (
            "acoustic/xia-homogeneous",
            "case.physics.forcing_term.sources.0.drive.gain.frequency=30.0",
            "source.gain",
            "frequency",
            30.0,
        ),
        (
            "acoustic/xia-homogeneous",
            "++case.physics.forcing_term.sources.0.drive.gain.delay=0.1",
            "source.gain",
            "delay",
            0.1,
        ),
        (
            "motion/cylinder_radius_ramp",
            "case.obstacles.0.drive.radius.y1=30.0",
            "body.radius",
            "y1",
            30.0,
        ),
    ],
    ids=["source-frequency", "source-delay", "obstacle-ramp"],
)
def test_a_drive_can_be_overridden_from_the_command_line(
    case: str, override: str, track: str, field: str, value: float
) -> None:
    """The override reaches the generated track, once: the drive is folded again after
    it, and the track the first fold generated is not mistaken for a hand-written
    one."""
    run_cfg = compose_case(case, [override])

    assert run_cfg.runtime_control is not None
    generated = run_cfg.runtime_control.tracks[track]
    assert getattr(generated, field) == value
    assert [b.track for b in run_cfg.runtime_control.bindings].count(track) == 1

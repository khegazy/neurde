# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
`neurde.apps._launch`: what every Hydra app does before it runs.

CLI normalisation, the run config an app builds (and, with ``paths.resume_from``, the
one it refuses), the master-only announce of the resolved config, and the tracker the
app starts. W&B is the one external: `fake_wandb`.
"""

from __future__ import annotations

import json
import logging
import os
import time
from pathlib import Path

import pytest
import yaml
from neurde.apps._launch import (
    normalize_case_cli_overrides,
    normalize_rollout_cli,
    setup_tracker,
    write_app_result,
)
from neurde.campaigns.common.results import read_run_result
from neurde.campaigns.scaling import learned_closure_capacity as width
from neurde.logging.trackers.base import NullTracker
from neurde.runtime.distributed.process import make_process_config
from neurde.runtime.hydra.compose import compose_run_config
from neurde.runtime.launch import announce_run_config
from neurde.runtime.resume import ResumeConfigMismatchError
from tests.support.campaigns import production_like_argv, write_resume_run_dir
from tests.support.cases import build_run_config_from_argv, training_data
from tests.support.externals import fake_wandb

APP = "neurde.apps.simulate"
CASE = "sim=testing/minimal"


def test_hydra_apps_default_to_expandable_cuda_segments() -> None:
    assert os.environ["PYTORCH_CUDA_ALLOC_CONF"] == "expandable_segments:True"


@pytest.mark.parametrize(
    ("argv", "default_task", "expected"),
    [
        pytest.param(
            [
                "neurde.apps.check",
                CASE,
                "discretization.temporal.grid=100",
                "+case.problem.foo=bar",
                "optimizer=muon",
                "optimizer.type=Lion",
                "task.train.dataset.batch_size=7",
                "paths.data_root=./datasets_smoke",
            ],
            None,
            [
                "neurde.apps.check",
                CASE,
                "++discretization.temporal.grid=100",
                "++case.problem.foo=bar",
                "optimizer=muon",
                "++optimizer.type=Lion",
                "++task.train.dataset.batch_size=7",
                "++paths.data_root=./datasets_smoke",
            ],
            id="every key that is not a group choice is set",
        ),
        pytest.param(
            [APP, CASE],
            "simulate",
            [APP, CASE, "task=simulate"],
            id="the default task is added",
        ),
        pytest.param(
            [APP, CASE, "task=train_solver"],
            "simulate",
            [APP, CASE, "task=train_solver"],
            id="an explicit task is kept",
        ),
        pytest.param(
            [APP, CASE, "--cfg", "job"],
            "simulate",
            [APP, CASE, "task=simulate", "--cfg", "job"],
            id="the default task goes before the hydra flags",
        ),
        pytest.param(
            [APP, CASE, "paths.run_dir=out/here", "--cfg", "job"],
            "simulate",
            [
                APP,
                CASE,
                "++paths.run_dir=out/here",
                "task=simulate",
                "hydra.run.dir=out/here",
                "--cfg",
                "job",
            ],
            id="a run directory is where Hydra writes",
        ),
        pytest.param(
            [APP, CASE, "++paths.run_dir=out/here"],
            None,
            [APP, CASE, "++paths.run_dir=out/here", "hydra.run.dir=out/here"],
            id="however the run directory is added",
        ),
        pytest.param(
            [APP, CASE, "paths.run_dir=out/here", "hydra.run.dir=elsewhere"],
            None,
            [APP, CASE, "++paths.run_dir=out/here", "hydra.run.dir=elsewhere"],
            id="a Hydra directory that is named stays",
        ),
        pytest.param(
            [APP, CASE, "paths.run_dir=out/here", "paths.resume_from=out/before"],
            None,
            [
                APP,
                CASE,
                "++paths.run_dir=out/here",
                "++paths.resume_from=out/before",
            ],
            id="a resumed run writes Hydra's metadata to a directory of its own",
        ),
        pytest.param(
            [
                APP,
                "--config-dir",
                "experiments/paper",
                "--config-name",
                "train",
                "launch.seed=7",
                "paths.run_dir=out/here",
            ],
            None,
            [
                APP,
                "--config-dir",
                "experiments/paper",
                "--config-name",
                "train",
                "++launch.seed=7",
                "++paths.run_dir=out/here",
                "hydra.run.dir=out/here",
            ],
            id="the overrides stay one run of arguments after Hydra flags",
        ),
        pytest.param(
            [APP, "--config-dir", "experiments/paper", "--config-name", "train"],
            "simulate",
            [
                APP,
                "--config-dir",
                "experiments/paper",
                "--config-name",
                "train",
                "task=simulate",
            ],
            id="a default task goes after the flags when there is no override",
        ),
        pytest.param(
            [APP, CASE, "paths.run_dir=null"],
            None,
            [APP, CASE, "++paths.run_dir=null"],
            id="no run directory leaves Hydra its default",
        ),
    ],
)
def test_case_cli_overrides_are_normalized_in_place(
    argv: list[str], default_task: str | None, expected: list[str]
) -> None:
    normalize_case_cli_overrides(argv, default_task=default_task)

    assert argv == expected


@pytest.mark.parametrize(
    ("argv", "default_task", "needs"),
    [
        pytest.param(
            ["neurde.apps.train", "--help"], None, "`data=` and `task=`", id="train"
        ),
        pytest.param(
            ["neurde.apps.train", CASE, "-h"], None, "`task=`", id="train, case"
        ),
        pytest.param(
            ["neurde.apps.simulate", "--help"], "simulate", "`sim=`", id="simulate"
        ),
    ],
)
def test_help_without_the_case_prints_what_the_app_needs_instead_of_failing(
    argv: list[str],
    default_task: str | None,
    needs: str,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Hydra composes the config to print its help and cannot without the case (and the
    task), so the app prints its own usage and exits 0."""
    with pytest.raises(SystemExit) as exit_:
        normalize_case_cli_overrides(
            argv, default_task=default_task, description="Run the thing."
        )

    out = capsys.readouterr().out
    assert exit_.value.code == 0
    assert f"usage: python -m {argv[0]}" in out
    assert "Run the thing." in out
    assert needs in out


def test_help_with_the_case_and_the_task_is_left_to_hydra() -> None:
    argv = ["neurde.apps.train", CASE, "task=train_solver", "--help"]

    normalize_case_cli_overrides(argv)

    assert argv == ["neurde.apps.train", CASE, "task=train_solver", "--help"]


@pytest.mark.parametrize("suffix", [".h5", ".hdf5", ".vtkhdf", ".bp", ".H5"])
def test_a_positional_rollout_path_of_any_rollout_suffix_becomes_the_input_file(
    suffix: str,
) -> None:
    """Visualize and analyze share one rule, so both take the same suffixes."""
    argv = ["neurde.apps.visualize", f"run/rollout{suffix}", "plots=none"]

    normalize_rollout_cli(argv)

    assert argv == [
        "neurde.apps.visualize",
        f"task.input_file=run/rollout{suffix}",
        "plots=none",
    ]


@pytest.mark.parametrize(
    "first",
    ["--help", "task.input_file=run/rollout.h5", "run/notes.txt", "run/rollout"],
)
def test_a_first_argument_that_is_not_a_rollout_path_is_left_alone(first: str) -> None:
    argv = ["neurde.apps.visualize", first]

    normalize_rollout_cli(argv)

    assert argv == ["neurde.apps.visualize", first]


def test_the_resolved_run_config_is_stored_and_its_place_is_logged(
    caplog: pytest.LogCaptureFixture, tmp_path: Path
) -> None:
    run_cfg = compose_run_config(
        [
            *training_data("flow_around_objects/cylinder"),
            "task=train_closure",
            "model=learned_closure_mlp_g",
            f"paths.run_dir={tmp_path / 'run'}",
        ]
    )
    caplog.set_level(logging.INFO, logger="neurde.config")

    announce_run_config(run_cfg)

    stored = tmp_path / "run" / "resolved_config.yaml"
    assert caplog.messages == [f"Resolved run config: {stored}"]
    assert (
        yaml.safe_load(stored.read_text())["simulation"]["id"] == run_cfg.simulation.id
    )
    assert (tmp_path / "run" / "run_provenance.yaml").is_file()


def test_the_whole_resolved_run_config_is_logged_when_debugging(
    caplog: pytest.LogCaptureFixture,
) -> None:
    run_cfg = compose_run_config(["sim=testing/minimal", "task=simulate"])
    caplog.set_level(logging.DEBUG, logger="neurde.config")

    announce_run_config(run_cfg)

    assert caplog.messages[0] == "Resolved run config: not stored (no paths.run_dir)"
    assert f"id: {run_cfg.simulation.id}" in caplog.messages[1]


def test_a_run_without_a_run_dir_leaves_no_provenance_sidecar(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    run_cfg = compose_run_config(["sim=testing/minimal", "task=simulate"])

    announce_run_config(run_cfg)

    assert run_cfg.paths.run_dir is None
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize(
    ("is_master", "logged"), [(False, False), (True, True)], ids=["worker", "master"]
)
def test_only_the_master_announces_the_run_config(
    caplog: pytest.LogCaptureFixture, is_master: bool, logged: bool
) -> None:
    run_cfg = compose_run_config(["sim=testing/minimal", "task=simulate"])
    caplog.set_level(logging.INFO, logger="neurde.config")

    announce_run_config(
        run_cfg, make_process_config(is_master=is_master, is_distributed=not is_master)
    )

    assert any("Resolved run config" in m for m in caplog.messages) is logged


def test_a_tracker_is_started_with_the_configured_tags_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    spy = fake_wandb(monkeypatch)
    run_cfg = compose_run_config(
        [
            *training_data("flow_around_objects/cylinder"),
            "task=train_closure",
            "model=learned_closure_mlp_g",
            "task.population=G",
            "launch.tracker.enabled=true",
            "launch.tracker.backend=wandb",
            "launch.tracker.tags=[smoke,debug]",
            "paths.run_dir=null",
        ]
    )

    setup_tracker(run_cfg)

    assert len(spy.inits) == 1
    assert spy.inits[0]["tags"] == ["smoke", "debug"]
    assert spy.inits[0]["group"] == "cylinder"


def test_a_worker_rank_starts_no_tracker(monkeypatch: pytest.MonkeyPatch) -> None:
    spy = fake_wandb(monkeypatch)
    run_cfg = compose_run_config(
        [
            *training_data("flow_around_objects/cylinder"),
            "task=train_closure",
            "model=learned_closure_mlp_g",
            "launch.tracker.enabled=true",
            "launch.tracker.backend=wandb",
        ]
    )

    tracker = setup_tracker(
        run_cfg, make_process_config(is_master=False, is_distributed=True)
    )

    assert isinstance(tracker, NullTracker)
    assert spy.inits == []


@pytest.mark.parametrize(
    ("record_run", "written"),
    [(True, True), (False, False)],
    ids=["a run records its id", "an eval leaves the training's file alone"],
)
def test_the_tracker_run_file_is_written_for_a_run_and_not_for_an_eval(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, record_run: bool, written: bool
) -> None:
    fake_wandb(monkeypatch)
    run_cfg = compose_run_config(
        [
            *training_data("flow_around_objects/cylinder"),
            "task=train_closure",
            "model=learned_closure_mlp_g",
            "launch.tracker.enabled=true",
            "launch.tracker.backend=wandb",
            f"paths.run_dir={tmp_path}",
        ]
    )

    setup_tracker(run_cfg, record_run=record_run)

    meta = tmp_path / "tracker_run.json"
    assert meta.exists() is written
    if written:
        assert json.loads(meta.read_text())["id"] == "abc123"


# ---- resuming a scaling run through the production argv ----------------------------


def test_a_resume_at_the_stored_width_resumes_in_the_stored_run_dir(
    tmp_path: Path,
) -> None:
    point = width.scale_point_asymmetric(256, 256)
    resume_root = write_resume_run_dir(
        tmp_path / "w256_resume",
        width.hydra_overrides_for_point(
            point, run_dir="outputs/scaling/cylinder_learned_closure_G/w256"
        ),
    )

    run_cfg = build_run_config_from_argv(
        production_like_argv(point, resume_from=resume_root.as_posix())
    )

    assert run_cfg.paths.run_dir == str(resume_root.resolve())


def test_a_resume_at_another_width_is_refused_naming_the_layers(
    tmp_path: Path,
) -> None:
    resume_root = write_resume_run_dir(
        tmp_path / "w128_run",
        width.hydra_overrides_for_point(
            width.scale_point_asymmetric(128, 128),
            run_dir="outputs/scaling/cylinder_learned_closure_G/w256",
        ),
    )
    argv = production_like_argv(
        width.scale_point_asymmetric(256, 256), resume_from=resume_root.as_posix()
    )

    with pytest.raises(ResumeConfigMismatchError, match="basis_layers"):
        build_run_config_from_argv(argv)


def test_a_resume_run_that_does_not_match_the_scale_point_is_refused(
    tmp_path: Path,
) -> None:
    resume_root = write_resume_run_dir(
        tmp_path / "w128_run",
        width.hydra_overrides_for_point(width.scale_point_asymmetric(128, 128)),
    )

    with pytest.raises(ValueError, match="coeff_layers"):
        width.assert_resume_run_matches_scale_point(
            resume_root, width.scale_point_asymmetric(256, 256)
        )


def test_an_app_without_a_result_of_its_own_reports_completed_or_failed(
    tmp_path: Path,
) -> None:
    run_cfg = compose_run_config(
        [
            *training_data("testing/minimal"),
            "task=coarse_grain",
            f"paths.run_dir={tmp_path}",
        ]
    )

    write_app_result(run_cfg, started=time.perf_counter() - 2.0)
    done = read_run_result(tmp_path)
    assert (done.status, done.error) == ("completed", None)
    assert done.metrics["wall_time_s"] == pytest.approx(2.0, abs=1.0)
    assert done.metadata == {
        "simulation_name": "testing/minimal",
        "task": "coarse_grain",
    }

    write_app_result(run_cfg, started=time.perf_counter(), error="no rollout")
    failed = read_run_result(tmp_path)
    assert (failed.status, failed.error) == ("failed", "no rollout")


def test_an_app_that_a_shutdown_stopped_reports_interrupted_and_a_failure_wins(
    tmp_path: Path,
) -> None:
    run_cfg = compose_run_config(
        [
            *training_data("testing/minimal"),
            "task=coarse_grain",
            f"paths.run_dir={tmp_path}",
        ]
    )

    write_app_result(run_cfg, started=time.perf_counter(), interrupted=True)
    stopped = read_run_result(tmp_path)
    assert (stopped.status, stopped.error, stopped.is_final) == (
        "interrupted",
        None,
        False,
    )

    write_app_result(
        run_cfg, started=time.perf_counter(), interrupted=True, error="no rollout"
    )
    assert read_run_result(tmp_path).status == "failed"


def test_an_app_reports_its_own_objective_metrics_checkpoint_and_metadata(
    tmp_path: Path,
) -> None:
    run_cfg = compose_run_config([CASE, "task=simulate"])

    write_app_result(
        run_cfg,
        started=time.perf_counter(),
        metrics={"accepted_steps": 7, "rejects": None},
        objective=7.0,
        objective_metric="accepted_steps",
        objective_goal="maximize",
        checkpoint_path=tmp_path / "optimal.pt",
        run_dir=tmp_path,
        metadata={"model_type": "learned_closure"},
    )

    result = read_run_result(tmp_path)
    assert (result.objective, result.objective_metric, result.objective_goal) == (
        7.0,
        "accepted_steps",
        "maximize",
    )
    assert result.metrics["accepted_steps"] == 7
    assert "wall_time_s" in result.metrics
    assert result.checkpoint_path == str(tmp_path / "optimal.pt")
    assert result.metadata["model_type"] == "learned_closure"
    assert result.metadata["task"] == "simulate"


def test_only_the_master_rank_reports_and_a_run_with_no_directory_reports_nothing(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    placed = tmp_path / "placed"
    run_cfg = compose_run_config(
        [
            *training_data("testing/minimal"),
            "task=coarse_grain",
            f"paths.run_dir={placed}",
        ]
    )
    worker = make_process_config(is_master=False, is_distributed=True)

    write_app_result(run_cfg, started=0.0, process_config=worker)
    assert not placed.exists()

    monkeypatch.chdir(tmp_path)
    write_app_result(
        compose_run_config([*training_data("testing/minimal"), "task=coarse_grain"]),
        started=0.0,
    )
    assert not list(tmp_path.rglob("run_result.json"))

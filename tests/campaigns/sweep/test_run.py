# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""`neurde.campaigns.sweep.run` (the sweep CLI): a ``--dry-run`` prints the command of a
representative trial, and every generic template renders overrides Hydra composes."""

from __future__ import annotations

import shlex
from pathlib import Path

import pytest
from neurde.campaigns.sweep.run import main as sweep_main
from neurde.runtime.hydra.compose import compose_run_config
from tests.support.cases import training_data

REPO = Path(__file__).resolve().parents[3]
SOLVER_DRY_RUN = [
    "sim=testing/minimal",
    "launch=perlmutter_regular",
]


@pytest.mark.parametrize(
    ("template", "extra", "expected"),
    [
        (
            "train_surrogate.yaml",
            [
                "sim=doubly_periodic/shear_layer",
                "launch=perlmutter_regular",
                "surrogate.observables=[density,velocity]",
                "surrogate.channels=2",
            ],
            ["surrogate.hidden_channels=64", "task.train.dataset.batch_size=16"],
        ),
        (
            "train_solver.yaml",
            [*SOLVER_DRY_RUN, "+backend=optuna"],
            ["optimizer.lr=0.0001", "task.train.dataset.batch_size=4"],
        ),
        (
            "train_solver.yaml",
            [*SOLVER_DRY_RUN, "+backend=nevergrad"],
            ["optimizer.lr=0.0001", "task.train.dataset.batch_size=4"],
        ),
    ],
    ids=["deephyper surrogate", "optuna solver", "nevergrad solver"],
)
def test_a_dry_run_prints_the_representative_trial_through_the_machine_script(
    capsys: pytest.CaptureFixture[str],
    template: str,
    extra: list[str],
    expected: list[str],
) -> None:
    sweep_main([str(REPO / "campaigns/sweep" / template), "--dry-run", *extra])
    output = capsys.readouterr().out

    assert "slurm_scripts/submit_perlmutter.sh" in output
    assert "--qos regular" in output
    for override in expected:
        assert override in output


@pytest.mark.parametrize(
    ("template", "case", "extra"),
    [
        (
            "train_solver.yaml",
            "mhd/orszag_tang_vortex",
            ["model=learned_closure_mlp_mhd"],
        ),
        (
            "train_closure.yaml",
            "mhd/orszag_tang_vortex",
            ["model=learned_closure_mlp_mhd", "task.population=F"],
        ),
        (
            "train_surrogate.yaml",
            "doubly_periodic/shear_layer",
            ["surrogate.observables=[density,velocity]", "surrogate.channels=2"],
        ),
    ],
)
def test_a_generic_template_renders_overrides_hydra_composes(
    capsys: pytest.CaptureFixture[str],
    template: str,
    case: str,
    extra: list[str],
    tmp_path: Path,
) -> None:
    # The dataset that the trial reads.
    root = f"paths.data_root={tmp_path}"
    training_data(case, [root])
    sweep_main(
        [
            str(REPO / "campaigns/sweep" / template),
            "--dry-run",
            f"sim={case}",
            "launch=local",
            *extra,
        ]
    )
    command = shlex.split(capsys.readouterr().out.strip().splitlines()[-1])
    overrides = command[command.index("neurde.apps.train") + 1 :]

    run_cfg = compose_run_config([*overrides, root])

    assert run_cfg.simulation_name == case
    assert f"task={run_cfg.task.name}" in overrides

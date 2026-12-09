# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
`neurde/runtime/slurm/submit.py` and `slurm_scripts/submit_frontier.sh`: the sbatch
command a job is submitted with, and the id Slurm answers with.

Slurm itself is not run: the command is built as data, and the Frontier script is run
with ``--dry-run``, which renders the sbatch line instead of submitting it.
"""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import pytest
from neurde.runtime.slurm.submit import (
    SlurmSubmitOptions,
    build_submit_command,
    parse_sbatch_job_id,
    submit_job,
)

REPO = Path(__file__).resolve().parents[3]


@pytest.mark.parametrize(
    ("output", "job_id"),
    [
        pytest.param("12345678\n", "12345678", id="parsable"),
        pytest.param("Submitted batch job 87654321\n", "87654321", id="default"),
        pytest.param("12345678;perlmutter\n", "12345678", id="parsable_with_cluster"),
        pytest.param(
            "Submitted batch job 87654321 on cluster frontier\n",
            "87654321",
            id="default_with_cluster",
        ),
        pytest.param("sbatch: error: no node\n", None, id="no_id"),
    ],
)
def test_the_job_id_is_read_from_either_sbatch_output_form(
    output: str, job_id: str | None
) -> None:
    assert parse_sbatch_job_id(output) == job_id


def test_a_submit_command_carries_the_dependency_and_the_parsable_flag() -> None:
    options = SlurmSubmitOptions(
        machine="perlmutter",
        nodes=1,
        time="12:00:00",
        qos="regular",
        partition="regular",
        dependency_job_id="999",
        parsable=True,
        skip_policy=True,
    )
    command = build_submit_command(
        "train",
        ["case=testing/minimal", "task=train_solver"],
        options=options,
    )
    assert command[0:4] == [
        "bash",
        str(REPO / "slurm_scripts" / "submit_perlmutter.sh"),
        "train",
        "--parsable",
    ]
    assert "--dependency" in command
    dep_index = command.index("--dependency")
    assert command[dep_index + 1] == "999"
    assert command[command.index("--") :] == [
        "--",
        "case=testing/minimal",
        "task=train_solver",
    ]


@pytest.mark.parametrize(
    ("flags", "rendered"),
    [
        pytest.param(("--qos", "debug"), "--qos=debug", id="qos"),
        pytest.param(("--parsable",), "sbatch --parsable", id="parsable"),
    ],
)
def test_the_frontier_dry_run_renders_the_sbatch_command(
    flags: tuple[str, ...], rendered: str
) -> None:
    completed = subprocess.run(
        [
            "bash",
            "slurm_scripts/submit_frontier.sh",
            "train",
            *flags,
            "--dry-run",
            "--skip-policy",
            "--nodes",
            "1",
            "--time",
            "02:00:00",
            "--partition",
            "batch",
            "--",
            "case=testing/minimal",
            "task=train_solver",
        ],
        cwd=REPO,
        check=True,
        capture_output=True,
        text=True,
    )

    output = completed.stdout
    assert "sbatch" in output
    assert rendered in output
    assert "slurm_scripts/submit_frontier.sh --run-job train" in output
    assert "case=testing/minimal" in output
    assert "task=train_solver" in output


@pytest.mark.parametrize("machine", ["perlmutter", "frontier"])
@pytest.mark.parametrize(
    ("flags", "dependent"),
    [
        pytest.param((), False, id="no_dependency"),
        pytest.param(("--dependency", "123:124"), True, id="dependency"),
    ],
)
def test_a_job_that_waits_on_others_is_cancelled_when_they_do_not_end_well(
    machine: str, flags: tuple[str, ...], dependent: bool
) -> None:
    completed = subprocess.run(
        [
            "bash",
            f"slurm_scripts/submit_{machine}.sh",
            "train",
            *flags,
            "--dry-run",
            "--skip-policy",
            "--nodes",
            "1",
            "--time",
            "02:00:00",
            "--qos",
            "debug",
            "--",
            "case=testing/minimal",
            "task=train_solver",
        ],
        cwd=REPO,
        check=True,
        capture_output=True,
        text=True,
    )

    output = completed.stdout
    assert ("--dependency=afterok:123:124" in output) is dependent
    assert ("--kill-on-invalid-dep=yes" in output) is dependent


def _fake_sbatch(directory: Path, prints: str) -> dict[str, str]:
    """A ``PATH`` whose ``sbatch`` prints *prints*, as the ``extra_env`` of a
    submission."""
    directory.mkdir()
    sbatch = directory / "sbatch"
    sbatch.write_text(f"#!/bin/sh\necho '{prints}'\n", encoding="utf-8")
    sbatch.chmod(0o755)
    return {"PATH": f"{directory}{os.pathsep}{os.environ['PATH']}"}


def _frontier(extra_env: dict[str, str], *, dry_run: bool, parsable: bool) -> None:
    submit_job(
        "train",
        ["case=testing/minimal", "task=train_solver"],
        options=SlurmSubmitOptions(
            machine="frontier",
            time="02:00:00",
            gpus_per_node=1,
            skip_policy=True,
            dry_run=dry_run,
            parsable=parsable,
            extra_env=extra_env,
        ),
    )


def test_a_dry_run_renders_the_command_with_the_extra_environment(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The script reads ``PARTITION`` from its environment, so the dry run needs it."""
    _frontier({"PARTITION": "extended"}, dry_run=True, parsable=False)

    assert "--partition=extended" in capsys.readouterr().out


def test_a_real_submission_returns_the_job_id_sbatch_prints(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    env = _fake_sbatch(tmp_path / "bin", "4242")
    env["NEURDE_RUN_DIR"] = str(tmp_path / "run")

    job_id = submit_job(
        "train",
        [
            f"hydra.run.dir={tmp_path / 'run'}",
            "case=testing/minimal",
            "task=train_solver",
        ],
        options=SlurmSubmitOptions(
            machine="frontier",
            gpus_per_node=1,
            skip_policy=True,
            parsable=True,
            extra_env=env,
        ),
    )

    assert job_id == "4242"
    capsys.readouterr()


@pytest.mark.parametrize("parsable", [True, False])
def test_a_real_submission_that_prints_no_job_id_is_an_error(
    tmp_path: Path, parsable: bool
) -> None:
    """A chain stage that returned ``None`` would drop the dependency of the next."""
    env = _fake_sbatch(tmp_path / "bin", "queued")

    with pytest.raises(RuntimeError, match="could not parse SLURM job id"):
        submit_job(
            "train",
            [
                f"hydra.run.dir={tmp_path / 'run'}",
                "case=testing/minimal",
                "task=train_solver",
            ],
            options=SlurmSubmitOptions(
                machine="frontier",
                gpus_per_node=1,
                skip_policy=True,
                parsable=parsable,
                extra_env=env,
            ),
        )

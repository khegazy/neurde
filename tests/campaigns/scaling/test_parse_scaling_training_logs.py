# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""`scripts/campaigns/scaling/parse_scaling_training_logs.py`: what a Slurm error log
says about the W&B run it logged to."""

from __future__ import annotations

from pathlib import Path

import pytest
from scripts.campaigns.scaling.parse_scaling_training_logs import parse_slurm_err


@pytest.mark.parametrize(
    "link",
    [
        "https://wandb.ai/my-team/neurde/runs/abc123",
        "https://forge.coreweave.com/wandb/my-team/neurde/runs/abc123",
    ],
    ids=["before SDK 0.31", "CoreWeave Forge"],
)
def test_the_run_id_is_read_from_the_link_whatever_the_host(
    tmp_path: Path, link: str
) -> None:
    log = tmp_path / "cyl-closureG-w64-4242.err"
    log.write_text(f"wandb: View run at: {link}\n")

    assert parse_slurm_err(log).wandb_run_id == "abc123"


def test_the_last_run_of_a_log_that_started_two_is_the_one_reported(
    tmp_path: Path,
) -> None:
    log = tmp_path / "cyl-closureG-w64-4242.err"
    log.write_text(
        "wandb: View run at: https://wandb.ai/t/neurde/runs/first\n"
        "wandb: View run at: https://forge.coreweave.com/wandb/t/neurde/runs/second\n"
    )

    assert parse_slurm_err(log).wandb_run_id == "second"


def test_the_job_prefix_of_the_campaign_names_the_logs_it_reads(tmp_path: Path) -> None:
    log = tmp_path / "cyl-closureG-wide-w64-4242.err"
    log.write_text("")

    report = parse_slurm_err(log, "cyl-closureG-wide")
    assert (report.width, report.job_id) == ("w64", "4242")
    with pytest.raises(ValueError, match="cyl-closureG-w<width>-<job>.err"):
        parse_slurm_err(log)

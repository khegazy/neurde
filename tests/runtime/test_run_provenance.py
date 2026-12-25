# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""Tests for run provenance sidecar."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml
from neurde.runtime.run_provenance import (
    PROVENANCE_FILENAME,
    append_run_provenance,
    build_launch_record,
    record_run_launch,
)
from tests.support.externals import slurm_job_id


def test_append_run_provenance_creates_launches(tmp_path: Path) -> None:
    record = build_launch_record(
        run_dir=str(tmp_path),
        simulation_name="acoustic/mvp",
        case_id="mvp",
        task="train_solver",
        stamp="250628_120000_1",
        resume_from=None,
    )
    path = append_run_provenance(tmp_path, record)
    assert path.name == PROVENANCE_FILENAME
    payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    assert len(payload["launches"]) == 1
    assert payload["launches"][0]["case_id"] == "mvp"


def test_record_run_launch_appends_on_resume(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("STAMP", "250628_120000_1")
    record_run_launch(
        run_dir=str(tmp_path),
        simulation_name="acoustic/mvp",
        case_id="mvp",
        task="train_solver",
        resume_from=None,
    )
    record_run_launch(
        run_dir=str(tmp_path),
        simulation_name="acoustic/mvp",
        case_id="mvp",
        task="train_solver",
        resume_from=str(tmp_path),
    )
    payload = yaml.safe_load(
        (tmp_path / PROVENANCE_FILENAME).read_text(encoding="utf-8")
    )
    assert len(payload["launches"]) == 2
    assert payload["launches"][1]["resume_from"] == str(tmp_path)


def test_build_launch_record_slurm_log_paths(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    slurm_job_id(monkeypatch, "2847193")
    record = build_launch_record(
        run_dir=str(tmp_path),
        simulation_name="acoustic/mvp",
        case_id="mvp",
        task="train_solver",
        stamp="250628_120000_1",
        resume_from=None,
    )
    assert record["slurm_stdout"] == str(tmp_path / "logs" / "2847193" / "slurm.out")
    assert record["slurm_stderr"] == str(tmp_path / "logs" / "2847193" / "slurm.err")

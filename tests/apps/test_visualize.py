# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
`neurde.apps.visualize`: the standalone app run as the subprocess a user starts, with a
rollout path as its first argument.

The rollout is what a real simulation of a small case writes; Hydra's run directory is
under ``tmp_path``, and the app puts its figures in ``<run_dir>/plots``.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import h5py
import pytest
from PIL import Image
from tests.support.apps import REPO_ROOT
from tests.support.rollout_files import written_rollout


@pytest.fixture(scope="module")
def rollout(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return written_rollout(
        "testing/minimal",
        "case.discretization.spatial.grid=[6,4]",
        tmp_path=tmp_path_factory.mktemp("visualize_rollout"),
        steps=3,
    )


def _visualize(
    rollout_path: Path, run_dir: Path, *overrides: str
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [
            sys.executable,
            "-m",
            "neurde.apps.visualize",
            str(rollout_path),
            f"hydra.run.dir={run_dir}",
            *overrides,
        ],
        capture_output=True,
        text=True,
        timeout=300,
        cwd=REPO_ROOT,
    )


@pytest.mark.slow
def test_a_positional_rollout_path_is_drawn_into_the_run_directory(
    rollout: Path, tmp_path: Path
) -> None:
    run_dir = tmp_path / "run"

    process = _visualize(rollout, run_dir, "rollout_plots=snapshot")

    assert process.returncode == 0, process.stderr[-2000:]
    assert [p.name for p in (run_dir / "plots").iterdir()] == ["snapshot.png"]


@pytest.mark.parametrize(
    ("fmt", "magic"),
    [
        pytest.param("jpg", b"\xff\xd8\xff", marks=pytest.mark.slow),
        ("pdf", b"%PDF"),
    ],
)
def test_rollout_plots_output_format_is_the_suffix_and_the_format_of_the_snapshot(
    rollout: Path, tmp_path: Path, fmt: str, magic: bytes
) -> None:
    run_dir = tmp_path / "run"

    process = _visualize(
        rollout, run_dir, "rollout_plots=snapshot", f"rollout_plots.output.format={fmt}"
    )

    assert process.returncode == 0, process.stderr[-2000:]
    assert [p.name for p in (run_dir / "plots").iterdir()] == [f"snapshot.{fmt}"]
    assert (run_dir / "plots" / f"snapshot.{fmt}").read_bytes().startswith(magic)


def test_rollout_plots_backend_matplotlib_draws_the_snapshot_with_matplotlib(
    rollout: Path, tmp_path: Path
) -> None:
    run_dir = tmp_path / "run"

    process = _visualize(
        rollout,
        run_dir,
        "rollout_plots=snapshot",
        "rollout_plots.backend=matplotlib",
    )

    assert process.returncode == 0, process.stderr[-2000:]
    png = Image.open(run_dir / "plots" / "snapshot.png")
    assert png.info["Software"].startswith("Matplotlib")


@pytest.mark.slow
def test_rollout_plots_backend_plotly_draws_the_snapshot_through_kaleido(
    rollout: Path, tmp_path: Path
) -> None:
    run_dir = tmp_path / "run"

    process = _visualize(
        rollout, run_dir, "rollout_plots=snapshot", "rollout_plots.backend=plotly"
    )

    assert process.returncode == 0, process.stderr[-2000:]
    png = Image.open(run_dir / "plots" / "snapshot.png")
    assert "Software" not in png.info


def test_a_missing_rollout_file_stops_the_app_and_names_it(tmp_path: Path) -> None:
    missing = tmp_path / "missing.h5"

    process = _visualize(missing, tmp_path / "run", "rollout_plots=snapshot")

    assert process.returncode != 0
    assert f"FileNotFoundError: Rollout file not found: {missing}" in process.stderr


def test_a_rollout_the_renderer_cannot_read_fails_the_app(tmp_path: Path) -> None:
    not_a_rollout = tmp_path / "empty.h5"
    h5py.File(not_a_rollout, "w").close()
    run_dir = tmp_path / "run"

    process = _visualize(not_a_rollout, run_dir, "rollout_plots=snapshot")

    assert process.returncode != 0
    assert "Missing discretization attrs on rollout file" in process.stderr
    assert not list((run_dir / "plots").glob("*.png"))

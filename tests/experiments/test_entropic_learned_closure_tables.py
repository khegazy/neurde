# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""`experiments/entropic_learned_closure/tables.py`: the paper's tables from the runs of the
pipeline, on forecast files whose scores are known."""

from __future__ import annotations

import csv
import importlib.util
import json
from pathlib import Path
from types import ModuleType

import h5py
import numpy as np
import pytest
from neurde.campaigns.common.results import RunResult, write_run_result
from neurde.campaigns.grid.manifest import GridManifest, PlannedPoint
from neurde.campaigns.grid.plan import MANIFEST_FILENAME

REPO = Path(__file__).resolve().parents[2]
RE = "case.physics.parameters.reynolds"
N = 16


def _tables() -> ModuleType:
    spec = importlib.util.spec_from_file_location(
        "entropic_learned_closure_tables",
        REPO / "experiments/entropic_learned_closure/tables.py",
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _field(seed: int) -> np.ndarray:
    """A random divergence-free ``(2, N, N)`` field."""
    rng = np.random.default_rng(seed)
    stream = np.fft.fftn(rng.standard_normal((N, N)))
    k = np.fft.fftfreq(N, d=1.0 / N)
    kx, ky = np.meshgrid(k, k, indexing="ij")
    stream *= np.exp(-np.sqrt(kx**2 + ky**2) / 3.0)
    return np.stack(
        [
            np.fft.ifftn(2j * np.pi * ky * stream).real,
            np.fft.ifftn(-2j * np.pi * kx * stream).real,
        ]
    )


def _forecast(
    run_dir: Path, start: int, scale: float, *, reached: tuple[int, ...] = (1, 5)
) -> None:
    """A forecast file whose prediction is *scale* times its reference, at two horizons,
    asked for ``[1, 5]``."""
    reference = _field(start)
    target = np.stack([reference, reference], axis=1)[None]
    path = run_dir / "results" / "forecast" / f"forecast_t0-{start}.h5"
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "w") as forecast:
        forecast["observables/velocity/pred"] = scale * target
        forecast["observables/velocity/target"] = target
        forecast.attrs["neurde_forecast_requested_horizons"] = json.dumps([1, 5])
        forecast.attrs["neurde_forecast_reached_horizons"] = json.dumps(list(reached))


def _point(
    root: Path, stage: str, name: str, params: dict[str, object]
) -> PlannedPoint:
    run_dir = root / stage / name
    write_run_result(RunResult(status="completed", run_dir=str(run_dir)))
    return PlannedPoint(id=name, params=params, run_dir=str(run_dir))


def _write_stage(root: Path, stage: str, points: list[PlannedPoint]) -> None:
    manifest = GridManifest(
        name=stage, case=None, task="eval_solver", launch="local", points=points
    )
    manifest.write_json(root / stage / MANIFEST_FILENAME)


def _problem(group: str, reynolds: int, **extra: object) -> dict[str, object]:
    return {"case": f"{group}/case", RE: reynolds, "data_tier": N, **extra}


@pytest.fixture
def pipeline(tmp_path: Path) -> Path:
    learned_closure = []
    for seed, scale in ((1, 1.5), (2, 2.5)):
        point = _point(
            tmp_path,
            "eval",
            f"s{seed}",
            _problem("doubly_periodic", 50000, **{"launch.seed": seed}),
        )
        _forecast(Path(point.run_dir), 0, scale)
        _forecast(
            Path(point.run_dir), 1250, scale, reached=(1,) if seed == 2 else (1, 5)
        )
        learned_closure.append(point)
    _write_stage(tmp_path, "eval", learned_closure)
    elbm = _point(tmp_path, "elbm", "e", _problem("doubly_periodic", 50000))
    _forecast(Path(elbm.run_dir), 0, 3.0)
    _forecast(Path(elbm.run_dir), 1250, 3.0)
    _write_stage(tmp_path, "elbm", [elbm])
    return tmp_path


def test_each_forecast_file_is_scored_at_its_last_horizon_against_its_reference(
    pipeline: Path,
) -> None:
    rows = _tables().collect(pipeline)

    assert len(rows) == 6
    row = next(
        r
        for r in rows
        if (r["method"], r["seed"], r["half"]) == ("Learned closure", 1, "train")
    )
    assert row["problem"] == "DPSL-50K"
    assert (row["grid"], row["start"], row["horizon"], row["completed"]) == (N, 0, 5, 1)
    assert row["velocity_error"] == pytest.approx(0.5)
    assert row["palinstrophy_ratio"] == pytest.approx(1.5**2)


def test_the_first_start_is_the_training_half_and_a_run_that_stopped_early_is_not_completed(
    pipeline: Path,
) -> None:
    rows = _tables().collect(pipeline)

    halves = {(r["method"], r["seed"], r["start"]): r["half"] for r in rows}
    assert halves["Learned closure", 1, 0] == halves["Learned closure", 2, 0] == "train"
    assert halves["Learned closure", 1, 1250] == halves["ELBM", "", 1250] == "test"
    stopped = next(r for r in rows if (r["seed"], r["start"]) == (2, 1250))
    assert (stopped["horizon"], stopped["completed"]) == (1, 0)


def test_the_seeds_of_a_method_are_averaged_with_their_sample_standard_deviation(
    pipeline: Path,
) -> None:
    summary = _tables().summarize(_tables().collect(pipeline))

    learned_closure = next(
        e for e in summary if (e["method"], e["half"]) == ("Learned closure", "train")
    )
    assert (learned_closure["runs"], learned_closure["completed"]) == (2, 2)
    assert learned_closure["velocity_error_mean"] == pytest.approx((0.5 + 1.5) / 2)
    assert learned_closure["velocity_error_std"] == pytest.approx(
        np.std([0.5, 1.5], ddof=1)
    )
    elbm = next(e for e in summary if e["method"] == "ELBM")
    assert (elbm["runs"], elbm["velocity_error_std"]) == (1, "")
    test_half = next(
        e for e in summary if (e["method"], e["half"]) == ("Learned closure", "test")
    )
    assert test_half["completed"] == 1


def test_a_run_that_has_not_completed_is_not_scored(pipeline: Path) -> None:
    point = GridManifest.load(pipeline / "elbm" / MANIFEST_FILENAME).points[0]
    write_run_result(RunResult(status="failed", run_dir=point.run_dir))

    rows = _tables().collect(pipeline)

    assert "ELBM" not in {r["method"] for r in rows}


def test_the_script_writes_the_rows_the_summary_and_a_table_per_problem_and_half(
    pipeline: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _tables().main([str(pipeline)])

    out = pipeline / "tables"
    assert capsys.readouterr().out.split() == [
        str(out / "metrics.csv"),
        str(out / "summary.csv"),
        str(out / "tables.md"),
    ]
    with (out / "summary.csv").open() as handle:
        summary = list(csv.DictReader(handle))
    assert [(r["method"], r["half"]) for r in summary] == [
        ("ELBM", "test"),
        ("Learned closure", "test"),
        ("ELBM", "train"),
        ("Learned closure", "train"),
    ]
    tables = (out / "tables.md").read_text()
    assert "### DPSL-50K, train half" in tables
    assert "| 16² | Learned closure | 2/2 |" in tables
    assert "| 16² | ELBM | 1/1 |" in tables


def test_a_run_root_with_nothing_scored_is_an_error(tmp_path: Path) -> None:
    with pytest.raises(SystemExit, match="no completed forecast"):
        _tables().main([str(tmp_path)])

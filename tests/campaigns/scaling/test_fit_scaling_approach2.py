# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""`scripts/campaigns/scaling/fit_scaling_approach2.py`: the axis of the fit."""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import pytest
from scripts.campaigns.scaling.fit_scaling_approach2 import main
from tests.support.campaigns import sample_rows


def _fit(tmp_path: Path, *options: str) -> dict:
    rows = sample_rows()
    source = tmp_path / "isoflop_points.csv"
    with source.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    out = tmp_path / "fit.json"

    main(["--csv", str(source), "--output", str(out), *options])

    return json.loads(out.read_text())


def test_the_default_axis_is_the_parameter_count(tmp_path: Path) -> None:
    fit = _fit(tmp_path)

    assert fit["x_axis"] == "log10_n_parameters"


def test_the_width_axis_is_fitted_when_asked(tmp_path: Path) -> None:
    """The loss of the sample rows is a parabola in the width about 128."""
    fit = _fit(tmp_path, "--x-axis", "log10_width")

    assert fit["x_axis"] == "log10_width"
    assert {curve["x_axis"] for curve in fit["curves"]} == {"log10_width"}
    assert all(
        math.isclose(curve["vertex_width"], 10 ** (-curve["b"] / (2 * curve["a"])))
        for curve in fit["curves"]
    )


def test_an_axis_the_fit_does_not_know_is_refused(tmp_path: Path) -> None:
    with pytest.raises(SystemExit):
        _fit(tmp_path, "--x-axis", "depth")

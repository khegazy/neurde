# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
`neurde/io/rollout/read/paired.py`: reading a paired (prediction vs target) forecast
file.

Files are written by `write_paired_forecast_file`, in both backends; a single-profile
rollout is the real writer's, to check the reader refuses it.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from neurde.config.common.boundary_conditions import (
    BOUNDARY_CONDITIONS_ATTR,
    BoundaryConditions,
    dump_boundary_conditions_attr,
)
from neurde.config.common.rollout_backends import RolloutBackendOrAuto
from neurde.io.rollout.backends.adios2.grouped import load_bp_rollout
from neurde.io.rollout.layout import discretization_for_rollout_export
from neurde.io.rollout.read.paired import PairedRolloutReader
from neurde.io.rollout.write import write_paired_forecast_file
from tests.support.rollout_files import write_rollout

STEPS = np.array([10, 20, 40], dtype=np.int64)
DIAGNOSTICS = {
    "kinetic_energy": {
        "pred": np.array([1.0, 2.0, 3.0]),
        "target": np.array([3.0, 4.0, 5.0]),
    }
}


def _arrays() -> dict[str, np.ndarray]:
    velocity = np.zeros((1, 2, 3, 4, 4), dtype=np.float64)
    velocity[0, 0, 1] = 1.5
    density = np.ones((1, 1, 3, 4, 4), dtype=np.float64)
    return {
        "time/time_index": STEPS,
        "observables/velocity/pred": velocity,
        "observables/velocity/target": velocity + 1,
        "observables/density/pred": density,
        "observables/density/target": density * 2,
    }


@pytest.mark.parametrize("backend", ["hdf5", "adios2"])
def test_a_paired_forecast_file_reads_back_both_sides_at_each_record_step(
    tmp_path: Path, backend: RolloutBackendOrAuto
) -> None:
    path = tmp_path / f"forecast_t0-0.{'bp' if backend == 'adios2' else 'h5'}"
    write_paired_forecast_file(
        path,
        backend=backend,
        discretization=discretization_for_rollout_export((4, 4), 3),
        arrays=_arrays(),
    )

    with PairedRolloutReader.open(path) as reader:
        meta = reader.meta()
        pred = reader.read_at("velocity", 1, side="pred", channel=slice(None))
        target = reader.read_at("velocity", 1, side="target", channel=slice(None))
        density = reader.read_at("density", 0, side="target")

    assert meta.record_steps == (10, 20, 40)
    assert meta.contents.observables == ("density", "velocity")
    assert pred.shape == (2, 4, 4)
    np.testing.assert_allclose(pred[0], 1.5)
    np.testing.assert_allclose(target[0], 2.5)
    np.testing.assert_allclose(density, 2.0)


@pytest.mark.parametrize("backend", ["hdf5", "adios2"])
def test_the_boundary_conditions_of_a_forecast_are_read_back_when_the_file_records_them(
    tmp_path: Path, backend: RolloutBackendOrAuto
) -> None:
    channel = BoundaryConditions.model_validate({"Periodic": {"axes": ["x"]}})
    suffix = "bp" if backend == "adios2" else "h5"
    metas = {}
    for label, attrs in {
        "recorded": {BOUNDARY_CONDITIONS_ATTR: dump_boundary_conditions_attr(channel)},
        "unrecorded": {},
    }.items():
        path = tmp_path / f"{label}.{suffix}"
        write_paired_forecast_file(
            path,
            backend=backend,
            discretization=discretization_for_rollout_export((4, 4), 3),
            arrays=_arrays(),
            rollout_attrs=attrs,
        )
        with PairedRolloutReader.open(path) as reader:
            metas[label] = reader.meta()

    recorded = metas["recorded"].boundary_conditions
    assert recorded == channel
    assert recorded.non_periodic_axes(metas["recorded"].dimension or 0) == (1,)
    assert metas["unrecorded"].boundary_conditions is None


@pytest.mark.parametrize("backend", ["hdf5", "adios2"])
def test_a_forecast_clock_is_read_back_when_the_file_records_it(
    tmp_path: Path, backend: RolloutBackendOrAuto
) -> None:
    path = tmp_path / f"forecast_t0-0.{'bp' if backend == 'adios2' else 'h5'}"
    write_paired_forecast_file(
        path,
        backend=backend,
        discretization=discretization_for_rollout_export((4, 4), 3),
        arrays={**_arrays(), "time/time": np.array([0.5, 1.5, 3.0])},
    )

    with PairedRolloutReader.open(path) as reader:
        physical = reader.read_clock("time")
        convective = reader.read_clock("time_convection")

    assert physical is not None
    np.testing.assert_allclose(physical, [0.5, 1.5, 3.0])
    assert convective is None


def test_diagnostics_written_with_a_bp_forecast_are_read_back_with_it(
    tmp_path: Path,
) -> None:
    path = tmp_path / "forecast_t0-0.bp"
    write_paired_forecast_file(
        path,
        backend="adios2",
        discretization=discretization_for_rollout_export((4, 4), 3),
        arrays=_arrays(),
        diagnostics=DIAGNOSTICS,
        all_record_steps=STEPS,
    )

    handle = load_bp_rollout(path)
    try:
        np.testing.assert_allclose(
            np.squeeze(handle["diagnostics/kinetic_energy/pred"][:]), [1.0, 2.0, 3.0]
        )
        np.testing.assert_allclose(np.squeeze(handle["diagnostics/steps"][:]), STEPS)
    finally:
        handle.close()


def test_the_paired_reader_refuses_a_single_profile_rollout(tmp_path: Path) -> None:
    path = write_rollout(tmp_path, with_convection=False)

    with pytest.raises(ValueError, match="paired"):
        PairedRolloutReader.open(path)

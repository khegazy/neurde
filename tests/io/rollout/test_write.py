# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
`neurde/io/rollout/write.py`: flat array files, forecast diagnostics, backend resolution.

Files are written by the public writers here and read back through the same layer a
consumer uses (h5py for ``.h5``, `load_bp_rollout` for ``.bp``).
"""

from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np
import pytest
from neurde.config.common.rollout_backends import RolloutBackendOrAuto
from neurde.config.components.io import IOConfig
from neurde.io.rollout.backends.adios2.grouped import load_bp_rollout
from neurde.io.rollout.layout import discretization_for_rollout_export
from neurde.io.rollout.write import (
    infer_rollout_write_backend,
    resolve_configured_rollout_backend,
    write_flat_array_file,
    write_forecast_diagnostics,
    write_paired_forecast_file,
)
from pydantic import ValidationError
from tests.support.cases import compose_case


@pytest.mark.parametrize("backend", ["hdf5", "adios2"])
def test_a_flat_array_file_reads_back_the_arrays_it_was_given(
    tmp_path: Path, backend: RolloutBackendOrAuto
) -> None:
    path = tmp_path / f"eval_metrics{'.bp' if backend == 'adios2' else '.h5'}"
    arrays = {
        "loss": np.array([1.0, 2.0]),
        "density/pred_0": np.arange(16, dtype=np.float32).reshape(4, 4),
    }

    write_flat_array_file(
        path,
        arrays,
        backend=backend,
        io_config=IOConfig(adios2={"engine": "BP5"}) if backend == "adios2" else None,
        layout_profile="eval_metrics",
    )

    assert infer_rollout_write_backend(path) == backend
    if backend == "hdf5":
        with h5py.File(path, "r") as f:
            read = {name: np.asarray(f[name]) for name in arrays}
    else:
        handle = load_bp_rollout(path)
        read = {name: np.asarray(handle[name][...]) for name in arrays}
        handle.close()
    for name, values in arrays.items():
        np.testing.assert_array_equal(np.squeeze(read[name]), values)


def test_forecast_diagnostics_are_embedded_beside_the_paired_fields(
    tmp_path: Path,
) -> None:
    path = tmp_path / "forecast_t0-0.h5"
    steps = [10, 20]
    write_paired_forecast_file(
        path,
        backend="hdf5",
        discretization=discretization_for_rollout_export((4, 4), 2),
        arrays={
            "time/time_index": np.asarray(steps, dtype=np.int64),
            "observables/velocity/pred": np.zeros((1, 2, 2, 4, 4)),
            "observables/velocity/target": np.zeros((1, 2, 2, 4, 4)),
        },
    )
    diagnostics = {
        "kinetic_energy": {"pred": np.array([1.0, 2.0]), "target": np.array([3.0, 4.0])}
    }

    write_forecast_diagnostics(path, diagnostics=diagnostics, all_record_steps=steps)

    with h5py.File(path, "r") as f:
        assert list(f["diagnostics/steps"][...]) == steps
        np.testing.assert_array_equal(
            f["diagnostics/kinetic_energy/pred"][...], [1.0, 2.0]
        )
        np.testing.assert_array_equal(
            f["diagnostics/kinetic_energy/target"][...], [3.0, 4.0]
        )


def test_an_explicit_backend_is_the_configured_one() -> None:
    assert resolve_configured_rollout_backend(IOConfig(backend="adios2")) == "adios2"


def test_the_auto_backend_follows_the_suffix_of_the_path_hint(tmp_path: Path) -> None:
    hint = tmp_path / "rollout.bp"
    hint.mkdir()

    assert (
        resolve_configured_rollout_backend(IOConfig(backend="auto"), hint_path=hint)
        == "adios2"
    )


def test_the_none_backend_is_refused_when_the_io_block_is_built() -> None:
    with pytest.raises(ValidationError, match="backend"):
        IOConfig(backend="none")


def test_a_run_composed_with_the_none_backend_is_refused() -> None:
    with pytest.raises(ValidationError, match="backend"):
        compose_case("testing/minimal", ["io.backend=none"])


def test_writing_forecast_diagnostics_twice_overwrites_cleanly(tmp_path: Path) -> None:
    out = tmp_path / "diag.h5"
    diagnostics = {
        "kinetic_energy": {"pred": np.array([1.0, 2.0]), "target": np.array([3.0, 4.0])}
    }
    with h5py.File(out, "w") as f:
        f.attrs["layout_profile"] = "paired"
    write_forecast_diagnostics(out, diagnostics=diagnostics, all_record_steps=[10, 20])

    diagnostics["kinetic_energy"]["pred"][:] = [9.0, 9.0]
    write_forecast_diagnostics(out, diagnostics=diagnostics, all_record_steps=[10, 20])

    with h5py.File(out, "r") as f:
        assert list(f["diagnostics/steps"][...]) == [10, 20]
        assert np.allclose(f["diagnostics/kinetic_energy/pred"][...], [9.0, 9.0])
        assert np.allclose(f["diagnostics/kinetic_energy/target"][...], [3.0, 4.0])

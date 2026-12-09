# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""`neurde/io/rollout/discretization_metadata.py`: the ``discretization`` attribute a
rollout file stamps and reads back, units included."""

from __future__ import annotations

import json
from pathlib import Path

import h5py
import numpy as np
import pytest
from hypothesis import given
from neurde.config.common.discretization import DiscretizationConfig
from neurde.config.common.rollout_backends import RolloutBackendOrAuto
from neurde.io.rollout.discretization_metadata import (
    load_discretization_from_attrs,
    write_discretization_attrs,
)
from neurde.io.rollout.layout import discretization_for_rollout_export
from neurde.io.rollout.read.bp import read_bp_merged_attributes
from neurde.io.rollout.write import write_paired_forecast_file
from tests.support import strategies as st_k


@pytest.mark.property
@given(attrs=st_k.discretization_attrs())
def test_a_discretization_round_trips_through_file_attrs_with_its_units(
    attrs: dict[str, object],
) -> None:
    config = DiscretizationConfig.model_validate(attrs)

    with h5py.File("disc.h5", "w", driver="core", backing_store=False) as handle:
        write_discretization_attrs(handle, config)
        stamped = json.loads(handle.attrs["discretization"])
        round_trip = load_discretization_from_attrs(handle)

    assert stamped["spatial"]["unit"] == config.spatial.unit
    assert stamped["temporal"]["unit"] == config.temporal.unit
    assert round_trip.spatial.grid == config.spatial.grid
    assert round_trip.spatial.unit == config.spatial.unit
    assert round_trip.temporal.grid == config.temporal.grid
    assert round_trip.temporal.unit == config.temporal.unit


@pytest.mark.parametrize("backend", ["hdf5", "adios2"])
def test_both_backends_stamp_the_same_text_for_a_discretization(
    tmp_path: Path, backend: RolloutBackendOrAuto
) -> None:
    config = discretization_for_rollout_export((4, 4), 3)
    suffix = "bp" if backend == "adios2" else "h5"
    path = tmp_path / f"paired.{suffix}"
    write_paired_forecast_file(
        path,
        backend=backend,
        discretization=config,
        arrays={"time/time_index": np.arange(3)},
    )

    if backend == "adios2":
        stamped = read_bp_merged_attributes(str(path))["discretization"]
    else:
        with h5py.File(path, "r") as handle:
            stamped = handle.attrs["discretization"]

    assert stamped == json.dumps(config.to_attr_dict())

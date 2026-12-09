# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""The registry of rollout file backends: `neurde/config/common/rollout_backends.py`."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import ClassVar

import h5py
import numpy as np
import pytest
from neurde.config.common.rollout_backends import (
    ROLLOUT_BACKEND_REGISTRY,
    register_rollout_backend,
    require_readable_rollout_backend,
    rollout_backend_registration,
)
from neurde.config.components.io import IOConfig
from neurde.data.coarse_graining.config import CoarseGrainConfig
from neurde.io.dataset.layout import rollout_filename
from neurde.io.rollout.backends.hdf5.grouped import Hdf5GroupedRolloutWriter
from neurde.io.rollout.backends.hdf5.paired import Hdf5PairedForecastWriter
from neurde.io.rollout.backends.hdf5.writer import Hdf5Recording
from neurde.io.rollout.backends.recording import recording_backend
from neurde.io.rollout.read.file import open_rollout_file
from neurde.io.rollout.read.grouped import GroupedRolloutReader
from neurde.io.rollout.write import (
    eval_output_filename,
    forecast_output_filename,
    get_grouped_rollout_writer,
    get_paired_forecast_writer,
    infer_rollout_write_backend,
    resolve_configured_rollout_backend,
    resolve_rollout_write_backend,
    write_flat_array_file,
    write_grouped_rollout_file,
)
from pydantic import ValidationError
from tests.support.contexts import grid_config
from tests.support.rollout_files import written_rollout

MINI_SUFFIX = ".mini"


class MiniRecording(Hdf5Recording):
    """A plugin-style recording: the HDF5 recording under another name and suffix."""

    name: ClassVar[str] = "mini"
    suffix: ClassVar[str] = MINI_SUFFIX


class MiniGroupedWriter(Hdf5GroupedRolloutWriter):
    """A plugin-style grouped writer."""


class MiniPairedWriter(Hdf5PairedForecastWriter):
    """A plugin-style paired writer."""


@pytest.fixture
def mini_backend() -> Iterator[None]:
    register_rollout_backend(
        "mini",
        suffixes=(MINI_SUFFIX,),
        grouped_writer=(__name__, "MiniGroupedWriter"),
        paired_writer=(__name__, "MiniPairedWriter"),
        recording=(__name__, "MiniRecording"),
    )
    yield
    del ROLLOUT_BACKEND_REGISTRY["mini"]


def test_the_built_in_backends_are_hdf5_and_adios2() -> None:
    assert list(ROLLOUT_BACKEND_REGISTRY) == ["hdf5", "adios2"]


def test_the_built_in_loaders_are_the_classes_that_were_written_out() -> None:
    hdf5 = rollout_backend_registration("hdf5")
    adios2 = rollout_backend_registration("adios2")

    assert hdf5.grouped_writer == (
        "neurde.io.rollout.backends.hdf5.grouped",
        "Hdf5GroupedRolloutWriter",
    )
    assert hdf5.paired_writer == (
        "neurde.io.rollout.backends.hdf5.paired",
        "Hdf5PairedForecastWriter",
    )
    assert hdf5.recording == (
        "neurde.io.rollout.backends.hdf5.writer",
        "Hdf5Recording",
    )
    assert adios2.grouped_writer == (
        "neurde.io.rollout.backends.adios2.grouped",
        "Adios2GroupedRolloutWriter",
    )
    assert adios2.paired_writer == (
        "neurde.io.rollout.backends.adios2.paired",
        "Adios2PairedForecastWriter",
    )
    assert adios2.recording == (
        "neurde.io.rollout.backends.adios2.recording",
        "Adios2Recording",
    )


def test_the_built_in_suffixes_are_those_that_were_written_out() -> None:
    assert set(rollout_backend_registration("hdf5").suffixes) == {
        ".h5",
        ".hdf5",
        ".vtkhdf",
    }
    assert rollout_backend_registration("adios2").suffixes == (".bp",)


@pytest.mark.parametrize(
    ("name", "suffix"),
    [("a.h5", "hdf5"), ("a.hdf5", "hdf5"), ("a.vtkhdf", "hdf5"), ("a.BP", "adios2")],
)
def test_a_built_in_suffix_selects_its_backend(name: str, suffix: str) -> None:
    assert infer_rollout_write_backend(Path(name)) == suffix


def test_a_new_file_of_a_built_in_backend_takes_its_first_suffix() -> None:
    assert forecast_output_filename(3, "hdf5") == "forecast_t0-3.h5"
    assert forecast_output_filename(3, "adios2") == "forecast_t0-3.bp"
    assert eval_output_filename("evaluations", "hdf5") == "evaluations.h5"
    assert eval_output_filename("evaluations", "adios2") == "evaluations.bp"
    assert rollout_filename("hdf5") == "rollout.h5"
    assert rollout_filename("adios2") == "rollout.bp"
    assert rollout_filename("bp") == "rollout.bp"


def test_the_writers_of_a_built_in_backend_are_loaded_on_demand() -> None:
    assert isinstance(get_grouped_rollout_writer("hdf5"), Hdf5GroupedRolloutWriter)
    assert isinstance(get_paired_forecast_writer("hdf5"), Hdf5PairedForecastWriter)
    assert recording_backend("hdf5") is Hdf5Recording


def test_a_suffix_that_does_not_fit_the_backend_is_refused(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match=r"requires suffix \.bp"):
        resolve_rollout_write_backend(tmp_path / "a.h5", "adios2")


def test_an_unknown_backend_is_refused_with_the_registered_names() -> None:
    with pytest.raises(ValidationError, match=r"adios2.*hdf5"):
        IOConfig(backend="nope")
    with pytest.raises(ValueError, match=r"adios2.*hdf5"):
        get_grouped_rollout_writer("nope")
    with pytest.raises(ValueError, match=r"adios2.*hdf5"):
        recording_backend("nope")


def test_auto_and_any_case_of_a_name_pass_the_io_block() -> None:
    assert IOConfig(backend="auto").backend == "auto"
    assert IOConfig(backend=" HDF5 ").backend == "hdf5"


@pytest.mark.usefixtures("mini_backend")
def test_a_registered_backend_is_what_the_io_block_names() -> None:
    io = IOConfig(backend="mini")

    assert resolve_configured_rollout_backend(io) == "mini"


@pytest.mark.usefixtures("mini_backend")
def test_a_registered_suffix_selects_its_backend_and_names_its_files() -> None:
    assert infer_rollout_write_backend(Path("out.mini")) == "mini"
    assert (
        resolve_configured_rollout_backend(
            IOConfig(backend="auto"), hint_path=Path("out.mini")
        )
        == "mini"
    )
    assert forecast_output_filename(2, "mini") == "forecast_t0-2.mini"
    assert eval_output_filename("metrics", "mini") == "metrics.mini"
    assert rollout_filename("mini") == "rollout.mini"


@pytest.mark.usefixtures("mini_backend")
def test_a_registered_backend_loads_its_own_classes() -> None:
    assert isinstance(get_grouped_rollout_writer("mini"), MiniGroupedWriter)
    assert isinstance(get_paired_forecast_writer("mini"), MiniPairedWriter)
    assert recording_backend("mini") is MiniRecording


@pytest.mark.usefixtures("mini_backend")
def test_a_registered_backend_writes_the_file_that_a_caller_asks_for(
    tmp_path: Path,
) -> None:
    path = write_grouped_rollout_file(
        tmp_path / f"out{MINI_SUFFIX}",
        backend="mini",
        discretization=grid_config((4, 4)),
        observables={"density": np.ones((1, 1, 2, 4, 4))},
        dists={},
    )

    with h5py.File(path, "r") as handle:
        assert handle["observables/density"].shape[2] == 2


@pytest.mark.usefixtures("mini_backend")
def test_a_suffix_of_another_backend_is_refused_for_a_registered_one(
    tmp_path: Path,
) -> None:
    with pytest.raises(ValueError, match=r"requires suffix \.mini"):
        resolve_rollout_write_backend(tmp_path / "a.h5", "mini")


@pytest.mark.usefixtures("mini_backend")
def test_a_flat_file_of_a_backend_with_no_flat_writer_is_refused(
    tmp_path: Path,
) -> None:
    with pytest.raises(ValueError, match="mini"):
        write_flat_array_file(
            tmp_path / f"flat{MINI_SUFFIX}", {"a": np.zeros(2)}, backend="mini"
        )


@pytest.mark.usefixtures("mini_backend")
def test_a_simulation_that_names_a_registered_backend_records_with_it(
    tmp_path: Path,
) -> None:
    path = written_rollout(
        "testing/minimal", tmp_path=tmp_path, steps=3, backend="mini"
    )

    assert path.suffix == MINI_SUFFIX
    with h5py.File(path, "r") as handle:
        assert "observables" in handle


def test_a_registered_backend_has_no_reader_and_is_refused_by_name(
    mini_backend: None, tmp_path: Path
) -> None:
    path = tmp_path / f"rollout{MINI_SUFFIX}"
    path.touch()

    with pytest.raises(ValueError, match="'mini'.*hdf5 and adios2"):
        require_readable_rollout_backend("mini")
    with pytest.raises(ValueError, match="'mini'.*hdf5 and adios2"):
        GroupedRolloutReader(path, backend="mini")
    with pytest.raises(ValueError, match="'mini'.*hdf5 and adios2"):
        open_rollout_file(path, backend="mini")


def test_coarse_graining_refuses_a_registered_backend_it_cannot_write(
    mini_backend: None, tmp_path: Path
) -> None:
    source = tmp_path / "rollout.h5"
    source.touch()

    with pytest.raises(ValueError, match="io.backend='mini'"):
        CoarseGrainConfig(
            input_file=source,
            output_dir=tmp_path / "out",
            tier_layout="flat",
            io=IOConfig(backend="mini"),
        )


def test_an_unregistered_backend_is_refused_by_name_by_the_reader(
    tmp_path: Path,
) -> None:
    with pytest.raises(ValueError, match="unknown rollout backend 'nope'"):
        GroupedRolloutReader(tmp_path / "rollout.h5", backend="nope")


def test_a_second_registration_of_the_same_backend_is_accepted(
    mini_backend: None,
) -> None:
    register_rollout_backend(
        "mini",
        suffixes=(MINI_SUFFIX,),
        grouped_writer=(__name__, "MiniGroupedWriter"),
        paired_writer=(__name__, "MiniPairedWriter"),
        recording=(__name__, "MiniRecording"),
    )

    assert rollout_backend_registration("mini").suffixes == (MINI_SUFFIX,)


@pytest.mark.usefixtures("mini_backend")
def test_a_name_that_another_backend_holds_is_refused() -> None:
    with pytest.raises(ValueError, match="mini"):
        register_rollout_backend(
            "mini",
            suffixes=(".other",),
            grouped_writer=(__name__, "MiniGroupedWriter"),
            paired_writer=(__name__, "MiniPairedWriter"),
            recording=(__name__, "MiniRecording"),
        )


def test_a_suffix_that_another_backend_holds_is_refused() -> None:
    with pytest.raises(ValueError, match=r"\.bp"):
        register_rollout_backend(
            "clash_for_test",
            suffixes=(".bp",),
            grouped_writer=(__name__, "MiniGroupedWriter"),
            paired_writer=(__name__, "MiniPairedWriter"),
            recording=(__name__, "MiniRecording"),
        )
    assert "clash_for_test" not in ROLLOUT_BACKEND_REGISTRY


def test_a_suffix_must_start_with_a_dot() -> None:
    with pytest.raises(ValueError, match="suffix"):
        register_rollout_backend(
            "dotless_for_test",
            suffixes=("mini",),
            grouped_writer=(__name__, "MiniGroupedWriter"),
            paired_writer=(__name__, "MiniPairedWriter"),
            recording=(__name__, "MiniRecording"),
        )
    assert "dotless_for_test" not in ROLLOUT_BACKEND_REGISTRY

# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
`neurde/io/rollout/backends/hdf5/compression.py`: compressed rollouts read back exactly.

Compression is a storage choice: whatever codec the writer is told to use, the arrays
read back are bit-identical to those of the uncompressed rollout of the same case.
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import pytest
from hypothesis import given, settings
from neurde.config.components.io import IOConfig
from neurde.io.rollout.backends.hdf5.compression import (
    blosc2_codec,
    blosc2_codec_and_level,
    gzip_level,
)
from tests.support import strategies as st_k
from tests.support.assertions import log_messages
from tests.support.rollout_files import IOOverrides, written_rollout

CASE = "testing/minimal"
GRID = "case.discretization.spatial.grid=[4,4]"
STEPS = 3


def _datasets(path: Path) -> dict[str, np.ndarray]:
    """Every main (non-IC, non-sidecar) dataset of the rollout at *path*."""
    found: dict[str, np.ndarray] = {}
    with h5py.File(path, "r") as f:

        def visit(name: str, node: h5py.Dataset | h5py.Group) -> None:
            if isinstance(node, h5py.Dataset) and name.split("/")[0] in {
                "observables",
                "mesoscopic",
                "time",
            }:
                found[name] = node[...]

        f.visititems(visit)
    return found


@pytest.mark.parametrize("name", ["zstd", "ZSTD", " Lz4hc "])
def test_a_blosc2_codec_is_read_in_any_case(name: str) -> None:
    assert blosc2_codec(name) == name.strip().lower()


def test_an_unknown_blosc2_codec_is_refused() -> None:
    with pytest.raises(ValueError, match="blosc2_cname must be one of"):
        blosc2_codec("snappy")


@pytest.fixture(scope="module")
def uncompressed(tmp_path_factory: pytest.TempPathFactory) -> dict[str, np.ndarray]:
    path = written_rollout(
        CASE, GRID, tmp_path=tmp_path_factory.mktemp("plain"), steps=STEPS
    )
    return _datasets(path)


@pytest.mark.property
@settings(max_examples=8)
@given(codec=st_k.compression_codecs())
def test_a_compressed_rollout_reads_back_bit_exactly(
    uncompressed: dict[str, np.ndarray], codec: IOOverrides
) -> None:
    with tempfile.TemporaryDirectory() as directory:
        path = written_rollout(
            CASE, GRID, tmp_path=Path(directory), steps=STEPS, io=codec
        )
        read_back = _datasets(path)

    assert read_back.keys() == uncompressed.keys()
    for name, values in uncompressed.items():
        np.testing.assert_array_equal(read_back[name], values)


@pytest.mark.parametrize(
    ("codec", "summary"),
    [
        (
            {"compression": "blosc2", "blosc2_cname": "zstd", "compression_level": 5},
            "compression=blosc2 blosc2_cname=zstd level=5",
        ),
        ({}, "compression=off"),
    ],
    ids=["blosc2", "off"],
)
def test_the_writer_says_which_codec_it_creates_datasets_with(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
    codec: IOOverrides,
    summary: str,
) -> None:
    caplog.set_level("INFO")

    written_rollout(CASE, GRID, tmp_path=tmp_path, steps=STEPS, io=codec)

    assert any(summary in message for message in log_messages(caplog))


def test_a_blosc2_rollout_gives_the_filter_the_threads_it_is_asked_for(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The filter compresses on the threads ``io.blosc2_nthreads`` names (one thread
    when nothing says otherwise); a rollout without Blosc2 leaves them alone."""
    monkeypatch.setenv("BLOSC2_NTHREADS", "1")
    monkeypatch.setenv("BLOSC_NTHREADS", "1")

    written_rollout(CASE, GRID, tmp_path=tmp_path / "plain", steps=STEPS)
    assert os.environ["BLOSC2_NTHREADS"] == "1"

    written_rollout(
        CASE,
        GRID,
        tmp_path=tmp_path / "blosc2",
        steps=STEPS,
        io={"compression": "blosc2", "blosc2_nthreads": 3},
    )
    assert os.environ["BLOSC2_NTHREADS"] == "3"
    assert os.environ["BLOSC_NTHREADS"] == "3"


def test_a_per_step_vector_such_as_an_obstacles_position_is_compressed_like_the_fields(
    tmp_path: Path,
) -> None:
    """The ``(steps, D)`` series an obstacle records has no spatial axes: it is chunked
    a vector at a time, so a compressed rollout of a case with an obstacle is
    written."""
    case = "flow_around_objects/cylinder"
    overrides = (
        "case.discretization.spatial.grid=[24,16]",
        "case.obstacles.0.center={cell:[12,8]}",
        "case.obstacles.0.radius=4",
    )
    plain = written_rollout(case, *overrides, tmp_path=tmp_path / "plain", steps=2)
    packed = written_rollout(
        case,
        *overrides,
        tmp_path=tmp_path / "packed",
        steps=2,
        io={"compression": "blosc2", "blosc2_cname": "zstd", "compression_level": 1},
    )

    with h5py.File(plain, "r") as a, h5py.File(packed, "r") as b:
        (center,) = [key for key in a["obstacles"] if key.endswith("_center")]
        assert b[f"obstacles/{center}"].chunks == (2, 2)
        np.testing.assert_array_equal(
            b[f"obstacles/{center}"][...], a[f"obstacles/{center}"][...]
        )


def _stored_bytes(path: Path) -> int:
    """The bytes the main datasets of the rollout at *path* occupy on disk."""
    total = 0
    with h5py.File(path, "r") as f:

        def visit(name: str, node: h5py.Dataset | h5py.Group) -> None:
            nonlocal total
            if isinstance(node, h5py.Dataset) and name.split("/")[0] == "observables":
                total += node.id.get_storage_size()

        f.visititems(visit)
    return total


def test_blosc2_alone_compresses_and_level_zero_stores_the_chunks_as_they_are(
    tmp_path: Path,
) -> None:
    """``io.compression=blosc2`` with no level compresses (level 1), and the explicit
    level 0 is the way to store the chunks uncompressed under the filter."""
    grid = "case.discretization.spatial.grid=[32,32]"
    plain = written_rollout(CASE, grid, tmp_path=tmp_path / "plain", steps=STEPS)
    alone = written_rollout(
        CASE,
        grid,
        tmp_path=tmp_path / "alone",
        steps=STEPS,
        io={"compression": "blosc2"},
    )
    level_zero = written_rollout(
        CASE,
        grid,
        tmp_path=tmp_path / "zero",
        steps=STEPS,
        io={"compression": "blosc2", "compression_level": 0},
    )

    assert _stored_bytes(alone) < _stored_bytes(plain)
    assert _stored_bytes(alone) < _stored_bytes(level_zero)


@pytest.mark.parametrize(
    ("io", "resolved"),
    [
        ({}, ("zstd", 1)),
        ({"blosc2_cname": "lz4"}, ("lz4", 1)),
        ({"compression_level": 5}, ("zstd", 5)),
        ({"blosc2_cname": " LZ4HC ", "compression_level": 99}, ("lz4hc", 9)),
        ({"compression_level": 0}, ("zstd", 0)),
    ],
)
def test_the_blosc2_codec_and_level_default_to_zstd_at_level_one(
    io: dict[str, Any], resolved: tuple[str, int]
) -> None:
    config = IOConfig.model_validate({"compression": "blosc2", **io})

    assert blosc2_codec_and_level(config) == resolved


@pytest.mark.parametrize(
    ("level", "resolved"), [(None, 4), (0, 0), (6, 6), (12, 9), (-3, 0)]
)
def test_the_gzip_level_defaults_to_four_and_stays_within_zero_to_nine(
    level: int | None, resolved: int
) -> None:
    assert gzip_level(IOConfig(compression="gzip", compression_level=level)) == resolved


def test_the_blosc2_level_is_the_compression_level_and_there_is_no_second_knob() -> (
    None
):
    with pytest.raises(ValueError, match="blosc2_clevel"):
        IOConfig.model_validate({"compression": "blosc2", "blosc2_clevel": 3})

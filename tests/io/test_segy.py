# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
`neurde/io/segy.py`: the traces of a SEG-Y file, read with numpy alone.

The standard's IBM float is checked against words written out by hand (the standard's
own example, -118.625 = 0xC276A000), the other formats against what a writer built from
the byte layout stores, and the refusals against files that break one rule each.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from neurde.io.segy import read_segy_traces
from tests.support.segy import ibm_words, write_segy

IBM_RELATIVE_TRUNCATION = 16.0**-5
"""A 24-bit fraction whose leading hex digit is 1 holds 20 bits: the truncation bound."""


def test_ibm_floats_are_read_as_the_standard_defines_them(tmp_path: Path) -> None:
    """-118.625 is C276A000, 1 is 41100000, and a zero word is zero."""
    words = np.array([[0xC276A000, 0x41100000, 0x00000000]], dtype=np.uint32)
    path = tmp_path / "words.sgy"
    write_segy(path, words, code=1)

    traces = read_segy_traces(path)

    assert traces.dtype == np.float32
    assert traces.tolist() == [[-118.625, 1.0, 0.0]]


def test_ibm_floats_over_a_wide_range_are_read_to_the_formats_precision(
    tmp_path: Path,
) -> None:
    """Magnitudes from 1e-5 to 1e5 of both signs, each to the truncation of its
    fraction."""
    values = np.concatenate(
        [10.0 ** np.arange(-5, 6), -(10.0 ** np.arange(-5, 6)) * 1.37]
    )
    path = tmp_path / "range.sgy"
    write_segy(path, ibm_words(values)[None, :], code=1)

    traces = read_segy_traces(path)[0]

    assert np.all(np.abs(traces - values) <= IBM_RELATIVE_TRUNCATION * np.abs(values))
    assert np.all(np.sign(traces) == np.sign(values))


@pytest.mark.parametrize(
    ("code", "values"),
    [
        (2, [[-70000, 0, 123456789], [5, -5, 1]]),
        (3, [[-300, 0, 32000], [5, -5, 1]]),
        (5, [[-1.5, 0.0, 3.25e7], [2.0**-20, -(2.0**20), 1.0]]),
        (8, [[-100, 0, 127], [5, -5, 1]]),
    ],
    ids=["int32", "int16", "ieee-float", "int8"],
)
def test_the_other_formats_are_read_back_as_written(
    tmp_path: Path, code: int, values: list[list[float]]
) -> None:
    path = tmp_path / "formats.sgy"
    write_segy(path, np.array(values), code=code)

    traces = read_segy_traces(path)

    assert traces.shape == (2, 3)
    assert traces.tolist() == np.array(values, dtype=np.float32).tolist()


def test_extended_textual_headers_are_skipped(tmp_path: Path) -> None:
    values = np.arange(12, dtype=np.float32).reshape(3, 4)
    path = tmp_path / "extended.sgy"
    write_segy(path, values, code=5, extended_headers=2)

    assert read_segy_traces(path).tolist() == values.tolist()


def test_a_format_that_is_not_read_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "fixed_point.sgy"
    write_segy(path, np.zeros((1, 4), dtype=np.int32), code=2)
    raw = bytearray(path.read_bytes())
    raw[3224:3226] = (4).to_bytes(2, "big")
    path.write_bytes(bytes(raw))

    with pytest.raises(ValueError, match="format 4"):
        read_segy_traces(path)


def test_a_variable_number_of_extended_headers_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "variable.sgy"
    write_segy(path, np.zeros((1, 4), dtype=np.float32), code=5, extended_headers=-1)

    with pytest.raises(ValueError, match="extended headers"):
        read_segy_traces(path)


def test_a_file_that_ends_inside_a_trace_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "cut.sgy"
    write_segy(path, np.zeros((3, 4), dtype=np.float32), code=5)
    path.write_bytes(path.read_bytes()[:-4])

    with pytest.raises(ValueError, match="whole number"):
        read_segy_traces(path)


def test_traces_that_state_different_lengths_are_refused(tmp_path: Path) -> None:
    path = tmp_path / "ragged.sgy"
    write_segy(
        path, np.zeros((3, 4), dtype=np.float32), code=5, trace_header_samples=[4, 5, 4]
    )

    with pytest.raises(ValueError, match="do not all have 4 samples"):
        read_segy_traces(path)

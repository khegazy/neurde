# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Read the traces of a SEG-Y file with numpy alone.

``neurde.physics_schemes.acoustic.field`` imports it to load the arrays of an acoustic
medium. The file is separate so that the byte layout of the format stays apart from the
physics and needs no SEG-Y package.

The format is SEG-Y rev 1 (Norris and Faichney, eds., 2002, SEG Technical Standards
Committee). The file has a 3200-byte textual header, a 400-byte binary header and
optional extended textual headers of 3200 bytes each. The traces follow. Each trace has
a 240-byte header and its samples. All values are big-endian.

The reader takes only what the traces need. It reads the sample count and the data
format from the binary header. It checks that every trace header states the same sample
count. Format 1 is the IBM System/360 hexadecimal float. Its value is
``(-1)^s 16^(e - 64) f / 2^24`` for a sign bit ``s``, a 7-bit exponent ``e`` and a
24-bit fraction ``f``.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

TEXTUAL_HEADER_BYTES = 3200
BINARY_HEADER_BYTES = 400
TRACE_HEADER_BYTES = 240

SAMPLES_PER_TRACE_OFFSET = 3220
"""Bytes 3221-3222 of the file: the samples in each trace."""

DATA_FORMAT_OFFSET = 3224
"""Bytes 3225-3226 of the file: the format code of the samples."""

EXTENDED_HEADERS_OFFSET = 3504
"""Bytes 3505-3506 of the file: the number of extended textual headers (rev 1)."""

TRACE_SAMPLES_OFFSET = 114
"""Bytes 115-116 of a trace header: the samples in this trace."""

IBM_FLOAT = 1
SAMPLE_DTYPES = {
    IBM_FLOAT: np.dtype(">u4"),
    2: np.dtype(">i4"),
    3: np.dtype(">i2"),
    5: np.dtype(">f4"),
    8: np.dtype(">i1"),
}
"""
The stored dtype of each format code.

The IBM float is held as its raw 32 bits.
"""

IBM_FRACTION_BITS = 24
IBM_EXPONENT_BIAS = 64


def read_segy_traces(path: str | Path) -> np.ndarray:
    """
    Read the samples of every trace of a SEG-Y file.

    The function reads formats 1 (IBM float), 2, 3, 5 and 8. It refuses a file with a
    variable trace length, a variable number of extended headers or another format.

    Args:
        path: The SEG-Y file.

    Returns:
        The samples, with shape ``(traces, samples)``, in single precision.

    Raises:
        ValueError: If the file breaks a rule of the reader. The rules are a known data
            format code, a fixed number of extended headers and a stated sample count.
            The trace bytes must also make a whole number of traces, and every trace
            header must state the same sample count.
    """
    raw = np.fromfile(path, dtype=np.uint8)
    header = raw[: BINARY_HEADER_BYTES + TEXTUAL_HEADER_BYTES]

    def integer(offset: int, *, signed: bool = False) -> int:
        return int.from_bytes(
            header[offset : offset + 2].tobytes(), "big", signed=signed
        )

    samples = integer(SAMPLES_PER_TRACE_OFFSET)
    code = integer(DATA_FORMAT_OFFSET)
    extended = integer(EXTENDED_HEADERS_OFFSET, signed=True)
    if code not in SAMPLE_DTYPES:
        raise ValueError(
            f"{path}: SEG-Y data format {code} is not read (have {sorted(SAMPLE_DTYPES)})"
        )
    if extended < 0:
        raise ValueError(f"{path}: a variable number of extended headers is not read")
    if samples == 0:
        raise ValueError(f"{path}: the binary header states no samples per trace")

    dtype = SAMPLE_DTYPES[code]
    width = TRACE_HEADER_BYTES + samples * dtype.itemsize
    body = raw[
        TEXTUAL_HEADER_BYTES + BINARY_HEADER_BYTES + extended * TEXTUAL_HEADER_BYTES :
    ]
    if body.size % width:
        raise ValueError(
            f"{path}: {body.size} bytes of traces is not a whole number of "
            f"{width}-byte traces of {samples} samples"
        )
    traces = body.reshape(-1, width)
    stated = traces[:, TRACE_SAMPLES_OFFSET : TRACE_SAMPLES_OFFSET + 2].astype(np.int64)
    if ((stated[:, 0] << 8 | stated[:, 1]) != samples).any():
        raise ValueError(f"{path}: the traces do not all have {samples} samples")

    stored = np.ascontiguousarray(traces[:, TRACE_HEADER_BYTES:]).view(dtype)
    if code != IBM_FLOAT:
        return stored.astype(np.float32)
    bits = stored.astype(np.uint32)
    exponent = ((bits >> 24) & 0x7F).astype(np.int32) - IBM_EXPONENT_BIAS
    value = np.ldexp(
        (bits & 0xFFFFFF).astype(np.float64), 4 * exponent - IBM_FRACTION_BITS
    )
    return np.where(bits >> 31 == 1, -value, value).astype(np.float32)

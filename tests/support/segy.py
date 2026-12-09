# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
SEG-Y files on disk, written from the standard's byte layout (SEG-Y rev 1), for the
reader's tests.

The offsets are the standard's, not ``neurde.io.segy``'s.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from pathlib import Path

import numpy as np

STORED_DTYPES = {
    1: np.dtype(">u4"),
    2: np.dtype(">i4"),
    3: np.dtype(">i2"),
    5: np.dtype(">f4"),
    8: np.dtype(">i1"),
}
"""Format code to what is stored: the IBM float is its 32 bits."""


def ibm_words(values: np.ndarray) -> np.ndarray:
    """
    The IBM System/360 hexadecimal floats of *values*, as their 32-bit words.

    ``v = (-1)^s 16^(e - 64) f`` with ``1/16 <= f < 1`` and a 24-bit fraction, truncated
    as the format does.
    """
    words = []
    for value in values:
        if value == 0.0:
            words.append(0)
            continue
        _, binary_exponent = math.frexp(abs(value))
        hex_exponent = -(-binary_exponent // 4)
        fraction = abs(value) / 16.0**hex_exponent
        words.append(
            (0x80000000 if value < 0 else 0)
            | (hex_exponent + 64) << 24
            | int(fraction * (1 << 24))
        )
    return np.array(words, dtype=np.uint32)


def write_segy(
    path: Path,
    stored: np.ndarray,
    *,
    code: int = 5,
    extended_headers: int = 0,
    trace_header_samples: Sequence[int] | None = None,
) -> None:
    """
    A big-endian SEG-Y file of the traces *stored* (``(traces, samples)``, already in
    the format's own values: IBM words for code 1), with *extended_headers* extra
    textual headers.

    *trace_header_samples* states a sample count per trace header instead of the true
    one.
    """
    traces, samples = stored.shape
    binary = bytearray(400)
    binary[20:22] = samples.to_bytes(2, "big")
    binary[24:26] = code.to_bytes(2, "big")
    binary[304:306] = extended_headers.to_bytes(2, "big", signed=True)
    states = trace_header_samples or [samples] * traces
    with path.open("wb") as out:
        out.write(bytes(3200))
        out.write(bytes(binary))
        out.write(bytes(3200 * max(extended_headers, 0)))
        for trace, stated in zip(
            stored.astype(STORED_DTYPES[code]), states, strict=True
        ):
            header = bytearray(240)
            header[114:116] = stated.to_bytes(2, "big")
            out.write(bytes(header))
            out.write(trace.tobytes())

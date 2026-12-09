# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""A local file served as an asset: the real fetch over a ``file://`` url, no network."""

from __future__ import annotations

import gzip
import hashlib
from pathlib import Path

from neurde.config.components.assets import AssetSpec


def asset_spec_for(source: Path, *, compressed: bool = False) -> AssetSpec:
    """The spec of *source*, or of its gzip when *compressed* (written beside it as
    ``<name>.gz``), with the checksum of the bytes it serves."""
    served = source
    if compressed:
        served = source.with_name(source.name + ".gz")
        served.write_bytes(gzip.compress(source.read_bytes()))
    return AssetSpec(
        url=served.as_uri(),
        sha256=hashlib.sha256(served.read_bytes()).hexdigest(),
        compression="gzip" if compressed else None,
        citation="a test file",
    )

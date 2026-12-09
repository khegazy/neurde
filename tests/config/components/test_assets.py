# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""`neurde/config/components/assets.py`: what an external file's declaration must say."""

from __future__ import annotations

import pytest
from neurde.config.components.assets import AssetSpec
from pydantic import ValidationError

SHA = "a" * 64
CITATION = "Martin, Wiley and Marfurt (2006), The Leading Edge 25(2)"


def spec(**overrides: object) -> AssetSpec:
    fields: dict[str, object] = {
        "url": "https://example.org/data/vp.segy.gz",
        "sha256": SHA,
        "compression": "gzip",
        "citation": CITATION,
    }
    return AssetSpec.model_validate(fields | overrides)


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"url": "ftp://example.org/vp.segy.gz"}, "must start with"),
        ({"url": "https://example.org/data/"}, "does not name a file"),
        ({"url": "https://example.org/vp.segy"}, "must end in"),
        ({"sha256": "abc"}, "sha256"),
        ({"sha256": "A" * 64}, "sha256"),
        ({"citation": ""}, "citation"),
        ({"compression": "zip"}, "compression"),
    ],
    ids=[
        "physics",
        "no-file",
        "gzip-without-suffix",
        "short-checksum",
        "uppercase-checksum",
        "no-citation",
        "unread-compression",
    ],
)
def test_a_declaration_that_cannot_be_fetched_is_refused(
    overrides: dict[str, object], message: str
) -> None:
    with pytest.raises(ValidationError, match=message):
        spec(**overrides)


def test_the_cached_name_drops_the_compression_suffix_only_when_compressed() -> None:
    assert spec().filename == "vp.segy"
    assert spec(url="https://example.org/a.gz", compression=None).filename == "a.gz"

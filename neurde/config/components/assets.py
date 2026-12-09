# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Define AssetSpec, the url, checksum, compression and citation of an external file.

A case lists such a file under ``case.assets`` by name. This file is separate so that
:mod:`neurde.context.assets` fetches and caches files without importing the case model.

A consumer asks for a file by its name, and :func:`neurde.context.assets.fetch` puts it
in the cache. The checksum is of the bytes the server sends. A changed or tampered file
is therefore refused, and the checksum names the cached copy.
"""

from __future__ import annotations

from pathlib import PurePosixPath
from typing import Literal
from urllib.parse import urlparse

from pydantic import BaseModel, ConfigDict, Field, model_validator

URL_SCHEMES = ("http", "https", "file")
GZIP_SUFFIX = ".gz"


class AssetSpec(BaseModel):
    """
    One external file: its url, the checksum of the download and its source.

    A case needs the file and neurde does not ship it.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    # The `http`, `https` or `file` url of the file. It ends in the name of the file,
    # and in `.gz` when `compression` is `gzip`.
    url: str
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    """The SHA-256 of the file as the server sends it (compressed, if it is)."""

    compression: Literal["gzip"] | None = None
    """
    How the download is compressed.

    The cached file is the decompressed one.
    """

    citation: str = Field(min_length=1)
    """Who made the data and under what terms it is offered."""

    @model_validator(mode="after")
    def _a_url_names_a_file(self) -> AssetSpec:
        parsed = urlparse(self.url)
        if parsed.scheme not in URL_SCHEMES:
            raise ValueError(f"url {self.url!r} must start with one of {URL_SCHEMES}")
        name = PurePosixPath(parsed.path).name
        if not name or parsed.path.endswith("/"):
            raise ValueError(f"url {self.url!r} does not name a file")
        if self.compression == "gzip" and not name.endswith(GZIP_SUFFIX):
            raise ValueError(
                f"a gzip asset's url must end in {GZIP_SUFFIX}: {self.url!r}"
            )
        return self

    @property
    def filename(self) -> str:
        """The name of the cached file: the url's, without the compression suffix."""
        name = PurePosixPath(urlparse(self.url).path).name
        return name.removesuffix(GZIP_SUFFIX) if self.compression == "gzip" else name

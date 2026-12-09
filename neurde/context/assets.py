# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The cache of a case's external files.

A case describes each file with an :class:`~neurde.config.components.assets.AssetSpec`.
`build_context` calls ``fetch`` to fill ``NeurdeContext.assets``. The app
``neurde.apps.fetch`` calls it to fill the cache before a job. The download, the cache
layout and the rank synchronisation live here, so both callers share one owner.

``fetch`` returns the local path of an asset and downloads it on the first ask. The
cache is ``$NEURDE_CACHE_DIR``, else ``$XDG_CACHE_HOME/neurde``, else ``~/.cache/neurde``.
A file lives in ``assets/<first 16 hex of its checksum>/``. So a changed upstream file
is a new entry and never the old one under a new name.

A true value of ``NEURDE_OFFLINE`` (see `neurde.utils.env.env_flag`) refuses a download.
A compute node without a network is served by ``python -m neurde.apps.fetch case=...``
on a login node that has one. That run fills a cache that the job can read.

Under a process group every rank calls ``fetch`` at the same point. Rank 0 downloads and
the others wait for it. So the cache must be one that all ranks see.
"""

from __future__ import annotations

import gzip
import hashlib
import os
import shutil
import tempfile
import urllib.request
from pathlib import Path

import torch.distributed as dist

from neurde.config.components.assets import AssetSpec
from neurde.runtime.distributed.collectives import barrier, process_group_ready
from neurde.utils.env import env_flag

CACHE_DIR_ENV = "NEURDE_CACHE_DIR"
OFFLINE_ENV = "NEURDE_OFFLINE"

CHUNK_BYTES = 1 << 20
TIMEOUT_SECONDS = 60.0
"""Longest a download waits on the server for its next bytes."""

USER_AGENT = "neurde-asset-fetch"
"""Some servers refuse a request that names no client."""

CHECKSUM_DIRECTORY_CHARS = 16


def cache_root() -> Path:
    """
    Return where the cache lives for this process.

    Returns:
        ``$NEURDE_CACHE_DIR`` if set, else ``$XDG_CACHE_HOME/neurde``, else
        ``~/.cache/neurde``.
    """
    override = os.environ.get(CACHE_DIR_ENV)
    if override:
        return Path(override).expanduser()
    base = os.environ.get("XDG_CACHE_HOME")
    return (Path(base) if base else Path.home() / ".cache") / "neurde"


def fetch(spec: AssetSpec) -> Path:
    """
    Return the cached file of an asset.

    The function downloads the file if it is absent and checks it against its checksum.
    A download whose SHA-256 differs from the checksum of the case raises `ValueError`.

    Args:
        spec: The asset: its url, SHA-256 checksum, file name and compression.

    Returns:
        The path of the file in the cache, valid on this rank after the call.

    Raises:
        FileNotFoundError: If the file is not cached and ``NEURDE_OFFLINE`` is set. Also
            if the file is missing on this rank after rank 0 downloaded it.
    """
    target = (
        cache_root() / "assets" / spec.sha256[:CHECKSUM_DIRECTORY_CHARS] / spec.filename
    )
    world_size = dist.get_world_size() if process_group_ready() else 1
    if (world_size == 1 or dist.get_rank() == 0) and not target.exists():
        if env_flag(OFFLINE_ENV):
            raise FileNotFoundError(
                f"{target} is not cached and {OFFLINE_ENV} is set: fetch {spec.url} with "
                "`python -m neurde.apps.fetch case=...` where there is a network"
            )
        _download(spec, target)
    barrier(world_size)
    if not target.exists():
        raise FileNotFoundError(
            f"{target} is missing on this rank: the cache ({CACHE_DIR_ENV}) must be "
            "shared by the ranks"
        )
    return target


def _download(spec: AssetSpec, target: Path) -> None:
    """
    Stream the url into the cache.

    The file appears whole and checked, or not at all.

    Raises:
        ValueError: If the SHA-256 of the download differs from the case's checksum.
    """
    target.parent.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256()
    request = urllib.request.Request(spec.url, headers={"User-Agent": USER_AGENT})
    with tempfile.TemporaryDirectory(dir=target.parent) as scratch:
        received = Path(scratch) / "download"
        with (
            urllib.request.urlopen(request, timeout=TIMEOUT_SECONDS) as response,
            received.open("wb") as out,
        ):
            while chunk := response.read(CHUNK_BYTES):
                digest.update(chunk)
                out.write(chunk)
        if digest.hexdigest() != spec.sha256:
            raise ValueError(
                f"{spec.url}: its SHA-256 is {digest.hexdigest()}, the case states "
                f"{spec.sha256}"
            )
        finished = Path(scratch) / spec.filename
        if spec.compression == "gzip":
            with gzip.open(received, "rb") as source, finished.open("wb") as out:
                shutil.copyfileobj(source, out, CHUNK_BYTES)
        else:
            received.replace(finished)
        finished.replace(target)

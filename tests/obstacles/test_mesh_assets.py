# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""Mesh asset lookup and hashing (`neurde.obstacles.mesh_assets`)."""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest
from neurde.obstacles.mesh_assets import (
    file_sha256,
    resolve_mesh_path,
)
from tests.support.obstacles import write_box_stl


def test_mesh_path_resolves_against_the_group_directory(tmp_path: Path) -> None:
    mesh_path = write_box_stl(tmp_path / "body.stl")

    assert resolve_mesh_path("body.stl", exp_dir=tmp_path) == mesh_path.resolve()


def test_a_missing_mesh_file_is_refused(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        resolve_mesh_path("missing.stl", exp_dir=tmp_path)


def test_the_asset_hash_is_the_sha256_of_the_file_content(tmp_path: Path) -> None:
    stl = write_box_stl(tmp_path / "hash_me.stl")

    assert file_sha256(stl) == hashlib.sha256(stl.read_bytes()).hexdigest()

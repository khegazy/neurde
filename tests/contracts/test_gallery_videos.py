# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The videos of the docs gallery are released assets that the page and manifest agree on.

A link to a video that the manifest does not name is dead on the deployed site. The
manifest may name videos that the page does not link: the docs workflow downloads none
of them now, so an unlinked video is not published. Git must not track a video either,
because ``.gitattributes`` would send it to LFS, which the docs workflow does not fetch.
"""

from __future__ import annotations

import re
import subprocess
from pathlib import Path

import pytest
from scripts.gallery_videos import (
    GALLERY,
    MANIFEST,
    pack,
    problems,
    read_manifest,
    sha256_of,
)

ROOT = GALLERY.parent.parent
LINK = re.compile(r"\(media/([\w.-]+\.mp4)\)")


def test_the_page_links_only_videos_that_the_manifest_names() -> None:
    _, files = read_manifest(MANIFEST)
    linked = set(LINK.findall((GALLERY / "index.qmd").read_text()))

    assert linked <= set(files)


def test_git_tracks_no_video_of_the_gallery() -> None:
    tracked = subprocess.run(
        ["git", "ls-files", "docs/gallery/media/*.mp4"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.split()

    assert tracked == []


def test_a_packed_manifest_agrees_with_its_directory(tmp_path: Path) -> None:
    media = tmp_path / "media"
    media.mkdir()
    (media / "a.mp4").write_bytes(b"first")
    (media / "b.mp4").write_bytes(b"second")
    manifest = tmp_path / "videos.yaml"

    files = pack(media, manifest, "tag-1")

    assert read_manifest(manifest) == ("tag-1", files)
    assert files == {
        "a.mp4": sha256_of(media / "a.mp4"),
        "b.mp4": sha256_of(media / "b.mp4"),
    }
    assert problems(media, files) == []


@pytest.mark.parametrize(
    ("change", "expected"),
    [
        ("remove", ["a.mp4: missing"]),
        ("edit", ["a.mp4: differs from the manifest"]),
        ("add", ["c.mp4: not in the manifest"]),
    ],
)
def test_a_video_that_is_missing_changed_or_extra_is_reported(
    tmp_path: Path, change: str, expected: list[str]
) -> None:
    (tmp_path / "a.mp4").write_bytes(b"first")
    files = {"a.mp4": sha256_of(tmp_path / "a.mp4")}
    if change == "remove":
        (tmp_path / "a.mp4").unlink()
    elif change == "edit":
        (tmp_path / "a.mp4").write_bytes(b"other")
    else:
        (tmp_path / "c.mp4").write_bytes(b"third")

    assert problems(tmp_path, files) == expected

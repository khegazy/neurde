# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Publish and fetch the videos of the docs gallery.

The repository keeps the stills of ``docs/gallery`` and not its videos. Git LFS would
need ``lfs: true`` in the docs workflow, would count against the LFS quota at each
deploy, and would keep every old render. The videos are instead assets of a release of
the repository, and ``docs/gallery/videos.yaml`` names the release and the SHA-256 of
every video. A page and its videos are therefore pinned together: a new render is a new
tag and a new manifest in one commit. It is a script and not part of the package,
because it serves the docs only.

    python scripts/gallery_videos.py pack TAG       # after a render: write the manifest
    gh release create TAG docs/gallery/media/*.mp4  # publish, once for each tag
    python scripts/gallery_videos.py fetch --repo OWNER/NAME
    python scripts/gallery_videos.py verify

``fetch`` runs ``gh release download``, so it works for a private repository when
``GH_TOKEN`` is set (the docs workflow passes its job token). It fails when a video is
missing or differs from the manifest, so a deploy cannot go out with dead links.
"""

from __future__ import annotations

import argparse
import hashlib
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path

import yaml

GALLERY = Path(__file__).resolve().parent.parent / "docs" / "gallery"
MEDIA = GALLERY / "media"
MANIFEST = GALLERY / "videos.yaml"
VIDEO_GLOB = "*.mp4"
READ_BYTES = 1 << 20


def sha256_of(path: Path) -> str:
    """
    Digest a file.

    Args:
        path: The file to read.

    Returns:
        The SHA-256 of the contents, in hexadecimal.
    """
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while block := stream.read(READ_BYTES):
            digest.update(block)
    return digest.hexdigest()


def pack(media: Path, manifest: Path, tag: str) -> dict[str, str]:
    """
    Write the manifest of the videos in a directory.

    Args:
        media: The directory that holds the videos.
        manifest: The file to write.
        tag: The release that will hold the videos.

    Returns:
        The digest of each video, by file name.
    """
    files = {path.name: sha256_of(path) for path in sorted(media.glob(VIDEO_GLOB))}
    manifest.write_text(
        "# The videos of the gallery, which are assets of the release `tag` and not\n"
        "# files of the repository. `scripts/gallery_videos.py` writes and checks it.\n"
        + yaml.safe_dump({"tag": tag, "files": files}, sort_keys=True)
    )
    return files


def read_manifest(manifest: Path) -> tuple[str, dict[str, str]]:
    """
    Read the manifest of the videos.

    Args:
        manifest: The file that ``pack`` wrote.

    Returns:
        The tag of the release and the digest of each video, by file name.
    """
    data = yaml.safe_load(manifest.read_text())
    return str(data["tag"]), dict(data["files"])


def problems(media: Path, files: dict[str, str]) -> list[str]:
    """
    List how the videos in a directory differ from a manifest.

    Args:
        media: The directory that holds the videos.
        files: The digest of each video, by file name.

    Returns:
        A line for each video that is missing, differs or is not in the manifest.
    """
    found: list[str] = []
    for name, digest in sorted(files.items()):
        path = media / name
        if not path.is_file():
            found.append(f"{name}: missing")
        elif sha256_of(path) != digest:
            found.append(f"{name}: differs from the manifest")
    found.extend(
        f"{path.name}: not in the manifest"
        for path in sorted(media.glob(VIDEO_GLOB))
        if path.name not in files
    )
    return found


def main(argv: Sequence[str] | None = None) -> int:
    """
    Pack, fetch or verify the videos of the gallery.

    Args:
        argv: The command line without the program name, or ``None`` for ``sys.argv``.

    Returns:
        The exit status: 0 when the videos agree with the manifest.
    """
    parser = argparse.ArgumentParser(
        description="Publish and fetch the videos of the docs gallery."
    )
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("verify", help="check the local videos against the manifest")
    pack_parser = commands.add_parser("pack", help="write the manifest of the videos")
    pack_parser.add_argument("tag", help="the release that will hold them")
    fetch_parser = commands.add_parser(
        "fetch", help="download the videos and check them"
    )
    fetch_parser.add_argument("--repo", required=True, help="OWNER/NAME of the release")
    args = parser.parse_args(argv)

    if args.command == "pack":
        files = pack(MEDIA, MANIFEST, args.tag)
        print(f"{len(files)} videos in {MANIFEST.name}, for release {args.tag}")
        return 0
    tag, files = read_manifest(MANIFEST)
    if args.command == "fetch":
        MEDIA.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            [
                *("gh", "release", "download", tag),
                *("--repo", args.repo),
                *("--dir", str(MEDIA)),
                *("--pattern", VIDEO_GLOB),
                "--clobber",
            ],
            check=True,
        )
    found = problems(MEDIA, files)
    for line in found:
        print(line, file=sys.stderr)
    if not found:
        print(f"{len(files)} videos agree with the manifest (release {tag})")
    return 1 if found else 0


if __name__ == "__main__":
    sys.exit(main())

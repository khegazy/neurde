# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The names of checkpoint files: the format, the newest file and a weights reference.

A checkpoint is written as ``<tag>_save-<kind>_step-<N>.pt``. The kind is ``optimal``,
``latest`` or ``milestone``. ``optimal`` is the best validation so far. ``latest`` is
the most recent save. ``milestone`` is a step that a scaling study asked for, and no
save deletes it. No other module spells the format.

The store, the training build, the Hydra compose step and the scaling campaigns import
this file. It is a separate file so that they read the format from one place.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

from neurde.utils.fs import PathLike, as_path, resolve_user_path


class CheckpointKind(StrEnum):
    """The kind of a checkpoint file: ``optimal``, ``latest`` or ``milestone``."""

    OPTIMAL = "optimal"
    LATEST = "latest"
    MILESTONE = "milestone"


STABLE_OPTIMAL_ALIAS = "save-optimal.pt"
"""
The stable name next to the stepped optimal files.

A campaign can pin ``checkpoints/save-optimal.pt`` without parsing step numbers. It is a
symlink to the newest optimal file, or a copy of it.
"""

_NAME = re.compile(
    r"^(?P<tag>.*?)_save-(?P<kind>optimal|latest|milestone)_step-(?P<step>\d+)\.pt$"
)

_RESUME_PRIORITY = {
    CheckpointKind.LATEST: 3,
    CheckpointKind.MILESTONE: 2,
    CheckpointKind.OPTIMAL: 1,
}
"""Of equal steps, the save a resume prefers: the latest, then a milestone, then an
optimal one."""


@dataclass(frozen=True)
class CheckpointName:
    """
    The parts of a checkpoint file name.

    Args:
        tag: The prefix of the file names of one store.
        kind: The kind of the checkpoint.
        step: The global step of the state in the file.
    """

    tag: str
    kind: CheckpointKind
    step: int


def checkpoint_filename(tag: str, kind: CheckpointKind, step: int) -> str:
    """
    Build the file name of a checkpoint.

    Args:
        tag: The prefix of the file names of one store.
        kind: The kind of the checkpoint.
        step: The global step of the state.

    Returns:
        The name ``<tag>_save-<kind>_step-<step>.pt``.
    """
    return f"{tag}_save-{kind}_step-{step}.pt"


def parse_checkpoint_name(path: PathLike) -> CheckpointName | None:
    """
    Split a checkpoint file name into its tag, kind and step.

    Args:
        path: The path of a file. Only its name is read.

    Returns:
        The parts of the name, or ``None`` for a file that is not a checkpoint.
    """
    match = _NAME.match(as_path(path).name)
    if match is None:
        return None
    return CheckpointName(
        match["tag"], CheckpointKind(match["kind"]), int(match["step"])
    )


def checkpoint_paths(
    directory: PathLike, kind: CheckpointKind | None = None, *, recursive: bool = False
) -> list[Path]:
    """
    List the checkpoint files of a directory.

    Args:
        directory: The directory to search.
        kind: The kind to keep. ``None`` keeps every kind.
        recursive: If true, the search includes the directories below *directory*.

    Returns:
        The paths of the files whose names parse, sorted. An empty list when *directory*
        does not exist.
    """
    root = as_path(directory)
    if not root.is_dir():
        return []
    found = root.rglob("*.pt") if recursive else root.glob("*.pt")
    return sorted(
        path
        for path in found
        if (name := parse_checkpoint_name(path)) is not None
        and (kind is None or name.kind == kind)
    )


def pick_latest_checkpoint_path(paths: Iterable[PathLike]) -> Path | None:
    """
    Pick the checkpoint that a resume starts from.

    The pick is the checkpoint of the largest step. Of equal steps it is the latest,
    then a milestone, then an optimal one. If no name parses, the pick is the newest
    file by modification time.

    Args:
        paths: The candidate files.

    Returns:
        The picked path, or ``None`` when *paths* is empty.
    """
    resolved = [as_path(path) for path in paths]
    named = [
        (name, path)
        for path in resolved
        if (name := parse_checkpoint_name(path)) is not None
    ]
    if named:
        return max(
            named, key=lambda item: (item[0].step, _RESUME_PRIORITY[item[0].kind])
        )[1]
    if not resolved:
        return None
    return max(resolved, key=lambda path: path.stat().st_mtime)


def resolve_weights_ref(ref: PathLike, name: str) -> Path:
    """
    Resolve a weights reference to a checkpoint file.

    A file is itself. A directory is a training run or the ``checkpoints`` directory of
    one. The function returns the newest optimal checkpoint of the component, in the
    first of these places that holds one: ``checkpoints/<name>/``, ``<name>/``,
    ``checkpoints/`` and the directory itself. A solver run keeps each closure and its
    ``stabilizer`` in ``checkpoints/<name>/``. A checkpoint says which component it is
    (``neurde.checkpoints.interface``). A directory that holds the file of another
    component is refused at load and not read.

    Args:
        ref: A checkpoint file, or a directory that holds checkpoints.
        name: The name of the component, as in ``weights.<name>``.

    Returns:
        The path of the checkpoint file.

    Raises:
        FileNotFoundError: If *ref* is not a file and no optimal checkpoint is found.
    """
    path = resolve_user_path(ref)
    if path.is_file():
        return path
    places = [path / "checkpoints" / name, path / name, path / "checkpoints", path]
    for place in places:
        found = pick_latest_checkpoint_path(
            checkpoint_paths(place, CheckpointKind.OPTIMAL)
        )
        if found is not None:
            return found
    raise FileNotFoundError(
        f"weights.{name}: {path} is not a checkpoint file and holds no optimal "
        f"checkpoint (looked in {', '.join(str(p) for p in places)})"
    )

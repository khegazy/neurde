# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Where a run's learned components keep their weights, and how they keep them.

``CheckpointSite`` is one frozen value that a build hands down. The solver, the closure
packages and the package root import it. The file imports no store code, so those
importers do not load the store with it.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

from neurde.utils.fs import PathLike, as_path

if TYPE_CHECKING:
    from neurde.config.components.training import ComponentTrainConfig


@dataclass(frozen=True, slots=True)
class CheckpointSite:
    """
    The directory a learned component writes its checkpoints in, and what it records.

    One site is handed down a build. A solver gives each component the site of a
    directory of its own (:meth:`child`). So every component keeps its files apart, and
    keeps them the same way.

    Args:
        root: The directory of the files. ``None`` for a component that keeps none.
        tag: The prefix of the file names.
        keep_latest: If true, a new checkpoint keeps the earlier ``latest`` and
            ``optimal`` files.
        train_config: The training config that the store writes beside the weights.
    """

    root: PathLike | None = None
    tag: str = ""
    keep_latest: bool = False
    train_config: ComponentTrainConfig | None = None

    def child(self, name: str) -> CheckpointSite:
        """
        Return the site of a component below this one.

        Args:
            name: The name of the component. It is the directory of its files.

        Returns:
            The same site with the root ``<root>/<name>``, or this site when it has no
            root.
        """
        if self.root is None:
            return self
        return replace(self, root=as_path(self.root) / name)


NO_CHECKPOINTS = CheckpointSite()
"""A component that keeps no checkpoint files."""

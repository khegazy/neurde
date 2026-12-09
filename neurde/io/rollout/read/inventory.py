# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The names a rollout file holds in each partition.

The file defines ``FieldInventory``, the dists, mesoscopic, observables, forcing,
obstacles and boundary names of a rollout file.

Both readers and ``paths.py`` use it, so it stands alone and neither reader owns the
type.
"""

from __future__ import annotations

from dataclasses import dataclass

from neurde.fields.constants import CATALOG_PARTITIONS, CatalogPartition
from neurde.utils.validate import require_choice


@dataclass(frozen=True)
class FieldInventory:
    """
    The names present in each partition of a rollout file.

    Args:
        dists: The population names under ``mesoscopic/dists/``.
        mesoscopic: The scalar field names directly under ``mesoscopic/``.
        observables: The observable names.
        forcing: The forcing names. The discovery functions in ``paths.py`` leave it
            empty.
        obstacles: The obstacle names. Only the discovery from an open handle fills it.
        boundary: The boundary names. The discovery functions in ``paths.py`` leave it
            empty.
    """

    dists: tuple[str, ...] = ()
    mesoscopic: tuple[str, ...] = ()
    observables: tuple[str, ...] = ()
    forcing: tuple[str, ...] = ()
    obstacles: tuple[str, ...] = ()
    boundary: tuple[str, ...] = ()

    def fields(self, source: CatalogPartition = "observables") -> tuple[str, ...]:
        """
        List the names of one partition.

        The function checks that *source* is a catalog partition with
        ``require_choice``.

        Args:
            source: The partition.

        Returns:
            The names of the partition.
        """
        require_choice("source dict", source, CATALOG_PARTITIONS)
        return getattr(self, source)

    def has(self, field: str, *, source: CatalogPartition = "observables") -> bool:
        """
        Tell whether a partition holds a name.

        Args:
            field: The name to look for.
            source: The partition.

        Returns:
            ``True`` if the partition holds *field*.
        """
        return field in self.fields(source)

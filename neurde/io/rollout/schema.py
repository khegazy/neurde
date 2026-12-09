# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The versioned attribute contract of a rollout file.

A file states which identity produced it and which contract it was written under. A file
that states neither, or states a different version, is not readable by this build.

The file holds logic and errors. `attrs.py` holds only names. Writers and readers of
both backends import it.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

from neurde.context.identity import SCHEMA_VERSION, Identity
from neurde.io.rollout.attrs import SCHEMA_VERSION_ATTR


class UnstampedRolloutError(ValueError):
    """
    A rollout file with no schema contract attribute.

    Args:
        file_path: The file that lacks the attribute.
    """

    def __init__(self, file_path: Path) -> None:
        super().__init__(
            f"{file_path} carries no {SCHEMA_VERSION_ATTR!r} attribute; "
            f"re-record it under the current contract (schema version "
            f"{SCHEMA_VERSION})."
        )


class SchemaVersionError(ValueError):
    """
    A rollout file written under a contract that this build does not read.

    Args:
        file_path: The file.
        version: The schema version that the file states.
    """

    def __init__(self, file_path: Path, version: int) -> None:
        super().__init__(
            f"{file_path} was written under schema version {version}; this build "
            f"reads version {SCHEMA_VERSION}. Re-record it."
        )


def schema_attrs(identity: Identity | None = None) -> dict[str, Any]:
    """
    Build the contract attributes that a writer stamps onto a rollout file.

    A file that a case produced carries its identity. A synthetic dataset is not the
    record of any run, so it carries the contract version alone.

    Args:
        identity: The identity of the run. `None` means a synthetic dataset.

    Returns:
        The attributes by name.
    """
    if identity is None:
        return {SCHEMA_VERSION_ATTR: SCHEMA_VERSION}
    return identity.as_attrs()


def require_schema(attrs: Mapping[str, Any], file_path: Path) -> int:
    """
    Return the schema version of a rollout file.

    Args:
        attrs: The attributes of the file.
        file_path: The file. The errors name it.

    Returns:
        The schema version.

    Raises:
        UnstampedRolloutError: If the file has no schema version attribute.
        SchemaVersionError: If the version differs from the one this build reads.
    """
    if SCHEMA_VERSION_ATTR not in attrs:
        raise UnstampedRolloutError(file_path)
    version = int(attrs[SCHEMA_VERSION_ATTR])
    if version != SCHEMA_VERSION:
        raise SchemaVersionError(file_path, version)
    return version

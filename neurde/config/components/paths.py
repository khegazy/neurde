# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Define PathsConfig, the ``paths:`` block, and the OptionalPath and RequiredPath types.

The block holds the data root, the dataset path, the run directory, the resume
checkpoint and the preprocessing directory. The two path types expand ``~``. This file
is separate because run_models keeps one component block in each file.
"""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

from pydantic import BaseModel, BeforeValidator, ConfigDict, PlainSerializer


def _coerce_optional_path(value: str | Path | None) -> Path | None:
    if value is None or value == "":
        return None
    return Path(value).expanduser()


def _coerce_path(value: str | Path | None) -> Path:
    if value is None or value == "":
        raise ValueError("path value is required")
    return Path(value).expanduser()


OptionalPath = Annotated[
    Path | None,
    BeforeValidator(_coerce_optional_path),
    PlainSerializer(
        lambda p: str(p) if p is not None else None, return_type=str | None
    ),
]
RequiredPath = Annotated[
    Path,
    BeforeValidator(_coerce_path),
    PlainSerializer(lambda p: str(p), return_type=str),
]


class PathsConfig(BaseModel):
    """The ``paths:`` block: where a run reads and writes."""

    model_config = ConfigDict(extra="forbid")

    # The directory that holds the simulation directories, laid out as
    # `{data_root}/{group}/{case_id}/{identity_key}/`.
    data_root: RequiredPath = Path("./datasets")
    # Optional absolute path to a specific HDF5 (CLI: paths.dataset_path=...).
    dataset_path: OptionalPath = None
    # The directory that the run writes checkpoints and logs to. The app sets it to the
    # Hydra output directory, or to the resumed directory.
    run_dir: OptionalPath = None
    # The run directory to continue. The run keeps writing into it, and its config must
    # match the stored one under the resume policy.
    resume_from: OptionalPath = None
    # Root of the optimal-grid preprocessing files. The default is the simulations/ tree.
    # The file of a case is <root>/<group>/preprocessing/<id>/optimal_grid.yaml.
    preprocessing_dir: OptionalPath = None

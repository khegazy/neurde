# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Resolve the rollout file of a simulation and build its dataset.

``neurde.data.loading`` calls :func:`get_dataset` for each split and each forecast
window. The file is separate from ``dataset.py`` because the file lookup needs
``neurde.io.dataset.resolve``, which the dataset class does not read.
"""

import inspect
from pathlib import Path
from typing import Any

import numpy as np

from neurde.config.components.training import SYNTHETIC_DATA_TYPE
from neurde.io.dataset.resolve import resolve_dataset_file
from neurde.utils.fs import PathLike

from .dataset import NeurdeDataset

_LOOKUP_KEYS = (
    "simulation",
    "file_name",
    "data_tier",
    "spatial_resolution",
    "dataset_path",
    "preferred_rollout_backend",
)
_ALLOWED_KEYS = frozenset(
    {*_LOOKUP_KEYS, *inspect.signature(NeurdeDataset).parameters}
    - {"data_root", "data_range"}
)


# **kwargs is the dataset block's open set of keys: the file lookup pops its own and
# the rest goes to NeurdeDataset (30 keywords), which names each key it reads.
def get_dataset(
    data_root: PathLike,
    data_range: tuple[float, float] | np.ndarray,
    **kwargs: Any,  # noqa: ANN401
) -> NeurdeDataset:
    """
    Build the dataset of the rollout file that a simulation resolves to.

    An explicit ``dataset_path`` that names an existing file gives the simulation
    directory and the file name. Otherwise the function looks the file up in the
    simulation directory by data tier, spatial resolution and backend. An ADIOS2 rollout
    is a directory and an HDF5 rollout is a file. The function pops the lookup keys from
    ``kwargs`` and passes the rest to :class:`NeurdeDataset`. A key that neither the
    lookup nor the dataset reads raises ``ValueError`` and lists the keys it allows.

    Args:
        data_root: Directory that holds the simulations (``paths.data_root``).
        data_range: Start and stop fractions of the rollout that the dataset reads.
        **kwargs: The open set of keys of the dataset block. The lookup keys are
            ``simulation``, ``file_name``, ``data_tier``, ``spatial_resolution``,
            ``dataset_path`` and ``preferred_rollout_backend``. ``NeurdeDataset`` takes
            the rest by name.

    Returns:
        The dataset of the resolved file.

    Raises:
        ValueError: If ``data_type`` is the synthetic equilibrium, if a key is not one
            that the lookup or the dataset reads, if a ``dataset_path`` file lies outside
            ``data_root``, or if no ``simulation`` is given or derived.
        FileNotFoundError: If the simulation directory or the resolved file does not
            exist.
    """
    if kwargs.pop("data_type", None) == SYNTHETIC_DATA_TYPE:
        raise ValueError(
            "synthetic_equilibrium pretrain does not use rollout HDF5 datasets; "
            "get_data routes train/valid loaders automatically."
        )

    unknown = sorted(set(kwargs) - _ALLOWED_KEYS)
    if unknown:
        raise ValueError(
            f"Unknown dataset key(s) {unknown}. Allowed keys: {sorted(_ALLOWED_KEYS)}."
        )

    simulation = kwargs.pop("simulation", None)
    file_name = kwargs.pop("file_name", None)
    data_tier = kwargs.pop("data_tier", None)
    spatial_resolution = kwargs.pop("spatial_resolution", None)
    dataset_path = kwargs.pop("dataset_path", None)
    preferred_backend = kwargs.pop("preferred_rollout_backend", None)

    resolved_root = Path(data_root).resolve()

    if dataset_path is not None and file_name is None:
        explicit = Path(dataset_path).expanduser()
        if not explicit.is_absolute():
            explicit = resolved_root / explicit
        explicit = explicit.resolve()
        if explicit.is_file() or explicit.is_symlink():
            if not explicit.is_relative_to(resolved_root):
                raise ValueError(
                    f"dataset_path {explicit} lies outside the data root {resolved_root}. "
                    "Move the rollout under paths.data_root or point paths.data_root "
                    "at its directory."
                )
            rel = explicit.relative_to(resolved_root)
            file_name = rel.name
            simulation = rel.parent.as_posix()

    if simulation is None:
        raise ValueError(
            "Missing required dataset field 'simulation' for a rollout dataset."
        )

    simulation_dir = Path(data_root) / simulation
    if file_name is None:
        if not simulation_dir.exists():
            raise FileNotFoundError(
                f"Simulation directory not found: {simulation_dir}. "
                f"Expected generated data under {data_root}."
            )
        explicit = Path(dataset_path) if dataset_path else None
        relative = resolve_dataset_file(
            simulation_dir,
            data_tier=data_tier,
            spatial_resolution=spatial_resolution,
            explicit_path=explicit,
            preferred_backend=preferred_backend,
        )
        rel_path = Path(relative)
        file_name = rel_path.name
        if rel_path.parent != Path("."):
            simulation = f"{simulation}/{rel_path.parent.as_posix()}"

    file_path = Path(data_root) / simulation / file_name
    # An ADIOS2 rollout is a directory (``rollout.bp``), an HDF5 one a file.
    if not (file_path.is_file() or file_path.is_symlink() or file_path.is_dir()):
        raise FileNotFoundError(
            f"Resolved dataset not found: {file_path}. "
            f"Check data_tier / spatial_resolution or pass paths.dataset_path."
        )

    dataset = NeurdeDataset(
        simulation=simulation,
        file_name=file_name,
        data_root=str(data_root),
        data_range=data_range,
        **kwargs,
    )

    return dataset

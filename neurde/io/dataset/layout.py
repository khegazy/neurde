# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Name the on-disk layout of the rollouts of a simulation: its tier slots and files.

A simulation directory holds one rollout file per tier, ``tiers/<key>/rollout.h5``, or
``rollout.bp`` for ADIOS2. Refined patches lie under ``patches/<index>/``. The
checkpoints of a run in progress lie under ``sim_checkpoints/``.

The manifest, the file lookup, the simulation runner, the refinement hierarchy and the
grid campaign import these names. The file is separate so that they share one layout.
"""

from __future__ import annotations

from pathlib import Path

from neurde.config.common.rollout_backends import rollout_backend_registration

TIER_DIR = "tiers"
FULL_TIER = "full"
ROLLOUT_H5 = "rollout.h5"
ROLLOUT_BP = "rollout.bp"
SIMULATION_CHECKPOINT_DIR = "sim_checkpoints"
"""
The directory under a simulation directory that holds what a rollout resumes from.

A rollout resumes from it until the rollout has run to its end.
"""
PATCH_DIR = "patches"
PATCH_STEM = "patch"


def tier_cells(data_tier: int | str | None) -> int | None:
    """
    Read the cells per axis that a tier request names.

    Args:
        data_tier: The tier request. ``full``, ``none``, ``""`` and ``None`` name the
            full tier.

    Returns:
        The number ``N`` of a numeric tier, or ``None`` for the full tier.
    """
    if data_tier in (None, "", FULL_TIER, "none"):
        return None
    return int(data_tier)


def is_full_tier(data_tier: int | str | None) -> bool:
    """
    Tell whether a tier request names the full-resolution tier.

    Args:
        data_tier: The tier request.

    Returns:
        ``True`` for ``full``, ``none``, ``""`` and ``None``, and ``False`` for a number.
    """
    return tier_cells(data_tier) is None


def tier_label(spatial: list[int] | tuple[int, ...]) -> str:
    """
    Return the directory name of a tier under ``tiers/``.

    Two-dimensional square grids use the compact ``64`` label. Higher-dimensional grids
    keep every axis, to avoid collisions with 2D tiers.

    Args:
        spatial: The cells of the tier along each axis.

    Returns:
        The label, such as ``64`` or ``64-64-32``.
    """
    dims = list(spatial)
    if len(dims) == 2 and len(set(dims)) == 1:
        return str(dims[0])
    return "-".join(str(x) for x in dims)


def tier_key(
    spatial: list[int] | tuple[int, ...] | None = None,
    *,
    data_tier: int | str | None = None,
) -> str:
    """
    Return the manifest and path key of a resolution tier.

    The first rule that applies decides:

    1. A ``data_tier`` in ``{"full", "none", ""}`` gives ``full``.
    2. A numeric ``data_tier`` gives ``tier_label(spatial)`` when ``spatial`` is set.
       Otherwise it gives ``str(int(data_tier))``.
    3. ``spatial`` alone gives ``tier_label(spatial)``. A shape request such as
       ``[256, 256]`` resolves to ``256`` and not to ``full``.
    4. Otherwise the key is ``full``.

    Args:
        spatial: The cells along each axis, or ``None``.
        data_tier: The tier request. ``None`` means no request.

    Returns:
        The key of the tier.
    """
    if data_tier is not None:
        if is_full_tier(data_tier):
            return FULL_TIER
        if spatial is not None:
            return tier_label(spatial)
        return str(int(data_tier))
    if spatial is not None:
        return tier_label(spatial)
    return FULL_TIER


def patch_rollout_path(rollout: Path, index: int = 0) -> Path:
    """
    Return the file of a refined patch of a run.

    The run is the one that writes *rollout*. The patch lies in the simulation's
    directory under ``patches/<index>/``, not in a tier. A tier is the whole domain at a
    resolution, and a patch is a part of it. The file name differs from the rollout's,
    so a search of the simulation directory for rollouts does not take it for one. A
    *rollout* outside a tier directory has the patches beside it.

    Args:
        rollout: The rollout file of the run.
        index: The index of the refined patch.

    Returns:
        The path ``<simulation_dir>/patches/<index>/patch<suffix>``. The suffix is that
        of *rollout*.
    """
    in_a_tier = rollout.parent.parent.name == TIER_DIR
    simulation_dir = rollout.parents[2] if in_a_tier else rollout.parent
    return simulation_dir / PATCH_DIR / str(index) / f"{PATCH_STEM}{rollout.suffix}"


def tier_directory(simulation_dir: Path, spatial: list[int] | tuple[int, ...]) -> Path:
    """
    Return the directory of a tier.

    Args:
        simulation_dir: The simulation directory.
        spatial: The cells of the tier along each axis.

    Returns:
        The path ``<simulation_dir>/tiers/<label>``.
    """
    return Path(simulation_dir) / TIER_DIR / tier_label(spatial)


def rollout_filename(backend: str) -> str:
    """
    Return the canonical rollout filename for an IO backend.

    Args:
        backend: The backend name, in any case, as a registered backend spells it.
            ``bp`` names ADIOS2.

    Returns:
        ``rollout`` and the first file suffix of the backend: ``rollout.h5`` for HDF5
        and ``rollout.bp`` for ADIOS2.
    """
    key = "adios2" if backend.lower() == "bp" else backend.lower()
    return f"rollout{rollout_backend_registration(key).suffixes[0]}"


def tier_rollout_path(
    simulation_dir: Path,
    spatial: list[int] | tuple[int, ...],
    *,
    backend: str = "hdf5",
) -> Path:
    """
    Return the rollout file of a tier.

    Args:
        simulation_dir: The simulation directory.
        spatial: The cells of the tier along each axis.
        backend: The backend that names the file. ``auto`` selects the HDF5 name.

    Returns:
        The path of the rollout file in the tier directory.
    """
    name = rollout_filename(backend) if backend != "auto" else ROLLOUT_H5
    return tier_directory(simulation_dir, spatial) / name


def full_tier_rollout_path(
    simulation_dir: Path,
    *,
    backend: str = "hdf5",
) -> Path:
    """
    Return the rollout file of the full tier.

    Args:
        simulation_dir: The simulation directory.
        backend: The backend that names the file. ``auto`` selects the HDF5 name.

    Returns:
        The path of the rollout file in ``tiers/full``.
    """
    name = rollout_filename(backend) if backend != "auto" else ROLLOUT_H5
    return full_tier_directory(simulation_dir) / name


def rollout_output_exists(path: Path) -> bool:
    """
    Tell whether a rollout output is on disk: an HDF5 file or an ADIOS2 BP5 directory.

    A BP5 output is a directory, so ``is_file()`` alone calls a written ``.bp`` missing.

    Args:
        path: The rollout file or directory.

    Returns:
        True when *path* is a file or a directory.
    """
    return path.is_file() or path.is_dir()


def relative_slot_path(tier_key_name: str, *, backend: str = "hdf5") -> str:
    """
    Return the path of a tier slot, relative to the simulation directory.

    Args:
        tier_key_name: The key of the tier, as :func:`tier_key` returns it.
        backend: The backend that names the file. ``auto`` selects the HDF5 name.

    Returns:
        The path ``tiers/<key>/<file name>``, as a string.
    """
    name = rollout_filename(backend) if backend != "auto" else ROLLOUT_H5
    return f"{TIER_DIR}/{tier_key_name}/{name}"


def full_tier_directory(simulation_dir: Path) -> Path:
    """
    Return the directory of the full tier.

    Args:
        simulation_dir: The simulation directory.

    Returns:
        The path ``<simulation_dir>/tiers/full``.
    """
    return Path(simulation_dir) / TIER_DIR / FULL_TIER


def infer_simulation_dir(input_file: Path) -> Path | None:
    """
    Guess the simulation directory from the path of a rollout file.

    A path with a ``tiers`` component gives the directory above its first ``tiers``. For
    any other path the function takes the parent of the file. It accepts that parent
    when it exists and holds a ``tiers`` directory, a manifest, a simulation config or a
    checkpoint directory.

    Args:
        input_file: The path of a rollout file.

    Returns:
        The simulation directory, or ``None`` when no rule applies.
    """
    from neurde.io.dataset.manifest import MANIFEST_FILE
    from neurde.io.rollout.layout import SIMULATION_CONFIG_FILE

    path = Path(input_file).resolve()
    parts = path.parts
    if TIER_DIR in parts:
        return Path(*parts[: parts.index(TIER_DIR)])
    parent = path.parent
    if not parent.is_dir():
        return None
    if (parent / TIER_DIR).is_dir():
        return parent
    if (parent / MANIFEST_FILE).is_file() or (
        parent / SIMULATION_CONFIG_FILE
    ).is_file():
        return parent
    if (parent / SIMULATION_CHECKPOINT_DIR).is_dir():
        return parent
    return None

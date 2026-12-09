# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Find the rollout file of a simulation directory for a tier or a spatial shape.

The lookup tries the manifest, then the tier slots, then every rollout file under the
directory. A file is HDF5 or BP. A request for a spatial shape reads the shape stamped
in each candidate file.

The dataset factory, the dataset check, the coarse-graining app and the Hydra compose
step import these functions. The file is separate from ``manifest.py`` and ``layout.py``
because it opens rollout files to compare their shapes, which they never do.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

from neurde.config.common.rollout_backends import (
    PersistentRolloutBackend,
    persistent_rollout_backend_search_order,
)
from neurde.io.rollout.attrs import DISCRETIZATION_ATTR
from neurde.io.rollout.discretization_metadata import load_discretization_from_attrs
from neurde.io.rollout.read.file import open_rollout_file

if TYPE_CHECKING:
    from neurde.io.rollout.read.paths import RolloutHandle

from neurde.io.dataset.layout import (
    ROLLOUT_BP,
    ROLLOUT_H5,
    TIER_DIR,
    full_tier_rollout_path,
    is_full_tier,
    tier_cells,
    tier_key,
    tier_rollout_path,
)
from neurde.io.dataset.manifest import manifest_resolve_relative

# Preferred on-disk layout under ``{data_root}/<simulation_subdir>/``:
#
#   manifest.yaml
#   tiers/full/rollout.h5     # full-resolution simulate output
#   tiers/<N>/rollout.h5      # coarse-grained training & eval tier


def _spatial_shape_from_handle(handle: RolloutHandle) -> tuple[int, ...] | None:
    """Return the grid that a rollout handle's ``discretization`` stamps."""
    if DISCRETIZATION_ATTR not in handle.attrs:
        return None
    try:
        grid = load_discretization_from_attrs(handle).spatial.grid
    except (KeyError, TypeError, ValueError):
        return None
    return None if grid is None else tuple(grid)


def read_spatial_shape(path: Path) -> tuple[int, ...] | None:
    """
    Read the spatial grid that a rollout file stamps.

    Every writer stamps the grid in the ``discretization`` attribute. The function
    returns ``None`` when the file cannot be opened or the attribute is missing or
    unreadable.

    Args:
        path: A grouped rollout file.

    Returns:
        The cells along each axis, or ``None``.
    """
    try:
        handle = open_rollout_file(path)
        try:
            return _spatial_shape_from_handle(handle)
        finally:
            handle.close()
    except OSError:
        return None


def _slot_candidates(
    simulation_dir: Path,
    target_shape: tuple[int, ...] | None,
    *,
    data_tier: int | str | None,
    preferred_backend: PersistentRolloutBackend | None = None,
) -> list[Path]:
    """
    Return the tier slot paths to try, in order.

    The paths lie under *simulation_dir*. The caller makes the first hit relative. A
    request for a specific shape or a numeric tier gets no silent fallback to the
    full-resolution slot. Otherwise ``spatial_resolution=[256, 256]`` with
    ``data_tier=None`` resolves to ``tiers/full/rollout.h5`` whenever the manifest lists
    only ``full``.

    Args:
        simulation_dir: The simulation directory.
        target_shape: The requested spatial shape, or ``None``.
        data_tier: The tier request.
        preferred_backend: The backend whose file names come first, or ``None``.

    Returns:
        The candidate paths, the manifest's first.
    """
    paths: list[Path] = []
    manifest_rel = manifest_resolve_relative(
        simulation_dir,
        data_tier=data_tier,
        spatial_resolution=list(target_shape) if target_shape else None,
    )
    if manifest_rel:
        paths.append(simulation_dir / manifest_rel)
    for backend in persistent_rollout_backend_search_order(preferred_backend):
        if target_shape is not None:
            paths.append(
                tier_rollout_path(simulation_dir, target_shape, backend=backend)
            )
        explicit_full = data_tier is not None and is_full_tier(data_tier)
        if target_shape is None or explicit_full:
            paths.append(full_tier_rollout_path(simulation_dir, backend=backend))
    return paths


def _iter_rollout_files(simulation_dir: Path) -> list[Path]:
    """List the files named ``rollout`` and the files in a tier below a directory."""
    files: list[Path] = []
    for pattern in ("*.h5", "*.bp"):
        for path in sorted(simulation_dir.rglob(pattern)):
            if path.name in (ROLLOUT_H5, ROLLOUT_BP):
                files.append(path)
                continue
            if TIER_DIR in path.parts:
                files.append(path)
    return files


def _shape_matches(
    path: Path,
    target: tuple[int, ...],
) -> bool:
    spatial = read_spatial_shape(path)
    return spatial is not None and spatial == target


def _first_existing(paths: list[Path]) -> Path | None:
    for path in paths:
        if path.is_file() or path.is_symlink():
            return path
    return None


def resolve_dataset_file(
    simulation_dir: Path,
    *,
    data_tier: int | str | None = None,
    spatial_resolution: list[int] | tuple[int, ...] | None = None,
    explicit_path: Path | None = None,
    preferred_backend: PersistentRolloutBackend | None = None,
) -> str:
    """
    Return the rollout file of a dataset, relative to its directory.

    The function tries these sources in order and returns the first hit:

    1. *explicit_path*, which must exist.
    2. The tier slots: the manifest's file, then the tier paths of each backend.
    3. For a shape request, the rollout files whose stamped shape matches. The newest
       wins.
    4. A flat ``rollout.h5`` or ``rollout.bp`` in the directory.
    5. The single ``.h5`` or ``.bp`` in the directory, or the newest of several.

    A shape request has no fallback to a file of another shape. An explicit path outside
    *simulation_dir* raises ``ValueError``.

    Args:
        simulation_dir: The simulation directory.
        data_tier: The tier request. ``full``, ``none``, ``""`` and ``None`` mean the
            full tier. A number ``N`` means the square shape ``(N, N)``.
        spatial_resolution: The requested spatial shape. It takes precedence over a
            numeric ``data_tier``.
        explicit_path: A rollout file to use as it is.
        preferred_backend: The backend whose file names come first, or ``None`` for the
            default order.

    Returns:
        The file, relative to *simulation_dir*, as a string.

    Raises:
        ValueError: If *explicit_path* lies outside *simulation_dir*.
        FileNotFoundError: If *explicit_path* is not a file, if *simulation_dir* does
            not exist, if no file has the requested shape, or if the directory holds no
            rollout.
    """
    if explicit_path is not None:
        path = explicit_path.expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError(f"Dataset path not found: {path}")
        if path.parent.resolve() == simulation_dir.resolve():
            return path.name
        if not path.is_relative_to(simulation_dir.resolve()):
            raise ValueError(
                f"Dataset path {path} lies outside the simulation directory "
                f"{simulation_dir.resolve()}."
            )
        return path.relative_to(simulation_dir.resolve()).as_posix()

    if not simulation_dir.is_dir():
        raise FileNotFoundError(f"Simulation directory not found: {simulation_dir}")

    target_shape: tuple[int, ...] | None = None
    if spatial_resolution is not None:
        target_shape = tuple(spatial_resolution)
    elif (n := tier_cells(data_tier)) is not None:
        target_shape = (n, n)

    for slot in _slot_candidates(
        simulation_dir,
        target_shape,
        data_tier=data_tier,
        preferred_backend=preferred_backend,
    ):
        if slot.is_file() or slot.is_symlink() or slot.is_dir():
            return str(slot.relative_to(simulation_dir))

    if target_shape is not None:
        matches = [
            p
            for p in _iter_rollout_files(simulation_dir)
            if _shape_matches(p, target_shape)
        ]
        if len(matches) == 1:
            return str(matches[0].relative_to(simulation_dir))
        if len(matches) > 1:
            newest = max(matches, key=lambda p: p.stat().st_mtime)
            return str(newest.relative_to(simulation_dir))
        raise FileNotFoundError(
            f"No dataset with spatial shape {target_shape} under {simulation_dir}. "
            f"Expected {relative_slot_hint(target_shape)} or a matching flat rollout file."
        )

    flat_rollout = _first_existing(
        [
            simulation_dir / ROLLOUT_H5,
            simulation_dir / ROLLOUT_BP,
        ]
    )
    if flat_rollout is not None:
        return str(flat_rollout.relative_to(simulation_dir))

    rollout_files = [
        p
        for p in list(simulation_dir.glob("*.h5")) + list(simulation_dir.glob("*.bp"))
        if p.is_file() or p.is_dir()
    ]
    if len(rollout_files) == 1:
        return rollout_files[0].name
    if len(rollout_files) > 1:
        newest = max(rollout_files, key=lambda p: p.stat().st_mtime)
        return newest.name

    raise FileNotFoundError(
        f"No rollout datasets found under {simulation_dir}. Run simulate first."
    )


def relative_slot_hint(target_shape: tuple[int, ...]) -> str:
    """
    Return the tier slot path of a spatial shape, relative to the simulation directory.

    Args:
        target_shape: The cells along each axis.

    Returns:
        The path ``tiers/<key>/rollout.h5``.
    """
    key = tier_key(target_shape)
    return f"{TIER_DIR}/{key}/{ROLLOUT_H5}"


def spatial_resolution_for_tier(
    data_tier: int | str | None,
    *,
    simulate_grid: list[int] | None,
) -> list[int] | None:
    """
    Map a tier to the spatial resolution of its model and dataset.

    A numeric tier is square and two-dimensional.

    Args:
        data_tier: The tier. ``full``, ``none``, ``""`` and ``None`` mean the full tier.
            A number ``N`` or its string means the shape ``[N, N]``.
        simulate_grid: The grid of the simulation, used for the full tier.

    Returns:
        The cells along each axis. For the full tier, a copy of *simulate_grid*, or
        ``None`` when it is empty or ``None``.
    """
    n = tier_cells(data_tier)
    if n is None:
        return list(simulate_grid) if simulate_grid else None
    return [n, n]

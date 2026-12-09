# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Sort the datasets of a rollout file into the groups that coarse graining treats alike.

``build_dataset_plan`` scans the datasets and returns a ``DatasetPlan``. The plan holds
the spatial, constant, 1-D time, initial-condition, fluid-fraction and geometry-mask
groups, and the datasets that the run copies unchanged.

It is separate from ``pipeline.py`` because the hdf5 and adios2 backends both read the
plan, and neither can import the pipeline.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from neurde.data.coarse_graining.config import CoarseGrainConfig
from neurde.data.coarse_graining.ops.vorticity import (
    VELOCITY_DATASET,
    VORTICITY_DATASET,
)
from neurde.fields import RolloutAxes
from neurde.io.rollout.contract import (
    GEOMETRY_DISK_GROUP,
    IC_ROOT,
    OBSTACLES_DISK_GROUP,
)
from neurde.io.rollout.layout import grouped_disk_path
from neurde.logging import NeurdeProcessLog

if TYPE_CHECKING:
    from neurde.io.rollout.read.paths import RolloutHandle, RolloutNode

logger = NeurdeProcessLog(__name__)


@dataclass
class DatasetMetaData:
    """
    The name, shape, dtype and rank of one dataset of the input file.

    Args:
        name: Path of the dataset in the rollout file.
        shape: Shape of the dataset on disk.
        dtype: Name of the dtype of the dataset.
        ndim: Number of axes of the dataset.
    """

    name: str
    shape: tuple[int, ...]
    dtype: str
    ndim: int


@dataclass
class DatasetPlan:
    """
    The datasets of the input file, sorted by how coarse graining treats each.

    The pipeline sets ``unrecorded_slots`` after it builds the plan.

    Args:
        datasets_spatial: Datasets that have the rollout axes and a spatial extent. The
            filter coarsens them.
        datasets_constant: Datasets that have the rollout axes and one cell along every
            spatial axis. The run reduces them along time only.
        datasets_1d_time: One-dimensional datasets with one value per time step, for
            example the clock. The run reduces them along time.
        other_datasets: Datasets that the run copies to the output unchanged.
        ref_shape: Shape of the spatial dataset with the most time steps.
        time_steps: Number of time steps of ``ref_shape``.
        temporal_factor: Number of fine time steps in each coarse frame, resolved from
            the config.
        vorticity_name: Path of the vorticity dataset that the output recomputes.
        velocity_name: Path of the velocity dataset, or None when the input has none.
        datasets_initial: The initial-condition fields (``initial_conditions/``, one
            frame of the fine grid). The run filters them like a frame of the time axis
            and does not reduce them along it.
        unrecorded_slots: Whether the input leaves time slots unrecorded.
            ``time/time_index`` is NaN there.
        fluid_fraction: The fluid volume fraction of the fine cells, ``(X..., T)``, or
            None. The run averages the fields over it and writes the porosity.
        initial_fluid_fraction: The same fraction for the initial state
            (``initial_conditions/obstacles/``), or None.
        geometry_masks: Paths of the masks of the fine grid under ``geometry/``, which a
            file without a fluid fraction keeps. The run coarsens each by its block
            extremum, so that they stay on the grid of the fields that they describe.
        geometry_history: Paths of ``geometry/history/``, the masks of an obstacle that
            moves, with ``geometry/history/slot``, the fine time slot of each change.
            The run coarsens the masks as ``geometry_masks`` and maps the slots to the
            coarse time axis.
    """

    datasets_spatial: dict[str, DatasetMetaData]
    datasets_constant: dict[str, DatasetMetaData]
    datasets_1d_time: dict[str, DatasetMetaData]
    other_datasets: dict[str, DatasetMetaData]
    ref_shape: tuple[int, ...]
    time_steps: int
    temporal_factor: int
    vorticity_name: str
    velocity_name: str | None = None
    datasets_initial: dict[str, DatasetMetaData] = field(default_factory=dict)
    unrecorded_slots: bool = False
    fluid_fraction: DatasetMetaData | None = None
    initial_fluid_fraction: DatasetMetaData | None = None
    geometry_masks: list[str] = field(default_factory=list)
    geometry_history: list[str] = field(default_factory=list)


def is_dataset_like(obj: RolloutNode) -> bool:
    """
    Tell whether a node of the rollout file is a dataset.

    Args:
        obj: A node of the file.

    Returns:
        True when the node has ``shape``, ``dtype`` and ``ndim``.
    """
    return all(hasattr(obj, attr) for attr in ("shape", "dtype", "ndim"))


def select_datasets(
    datasets: str | list[str],
    ignore_datasets: list[str],
    fin: RolloutHandle,
) -> list[str]:
    """
    List the dataset paths that the run processes.

    With ``datasets="all"`` the function lists every dataset of the file except the
    ignored ones. An explicit list replaces that selection. The function warns when
    ``ignore_datasets`` is set with an explicit list, because it ignores the setting.

    Args:
        datasets: ``"all"``, or the dataset path or list of dataset paths to process.
        ignore_datasets: Paths or base names that ``"all"`` skips.
        fin: The open input file.

    Returns:
        The dataset paths. An explicit list loses its blank entries and its surrounding
        spaces.
    """
    if datasets == "all":
        ignored = set(ignore_datasets)
        all_paths: list[str] = []

        def _visit(name: str, obj: RolloutNode) -> None:
            if not is_dataset_like(obj):
                return
            basename = name.rsplit("/", 1)[-1]
            if name in ignored or basename in ignored:
                return
            all_paths.append(name)

        fin.visititems(_visit)
        return all_paths
    if ignore_datasets:
        logger.warning(
            "ignore_datasets=%s is ignored because datasets is an explicit list.",
            list(ignore_datasets),
        )
    return [
        n.strip()
        for n in (datasets if isinstance(datasets, list) else [datasets])
        if n.strip()
    ]


def filter_datasets(
    fin: RolloutHandle, dataset_names: list[str], *, raise_if_none: bool = True
) -> dict[str, DatasetMetaData]:
    """
    Read the metadata of the named datasets.

    The function skips a name that is not a dataset and logs it.

    Args:
        fin: The open input file.
        dataset_names: Paths of the datasets to read.
        raise_if_none: Raise when no dataset remains.

    Returns:
        The metadata of each dataset, by path.

    Raises:
        ValueError: If no dataset remains and ``raise_if_none`` is set.
    """
    datasets: dict[str, DatasetMetaData] = {}
    for name in dataset_names:
        obj = fin[name]
        if not is_dataset_like(obj):
            logger.debug("Skipping non-dataset object: %s", name)
            continue
        datasets[name] = DatasetMetaData(
            name=name, shape=obj.shape, dtype=str(obj.dtype), ndim=obj.ndim
        )
    if not datasets and raise_if_none:
        raise ValueError("No datasets found to process.")
    return datasets


def _split_spatial_by_dominant_time(
    datasets_spatial: dict[str, DatasetMetaData],
    dims: RolloutAxes,
) -> tuple[dict[str, DatasetMetaData], dict[str, DatasetMetaData]]:
    if not datasets_spatial:
        raise ValueError(
            "No spatial dataset remains to coarsen: the input holds none after the "
            "vorticity, the constant images and the initial conditions are set aside."
        )
    t_axis = dims.T
    ref_t = max(meta.shape[t_axis] for meta in datasets_spatial.values())
    spatial: dict[str, DatasetMetaData] = {}
    rerouted: dict[str, DatasetMetaData] = {}
    for name, meta in datasets_spatial.items():
        if meta.shape[t_axis] != ref_t:
            rerouted[name] = meta
        else:
            spatial[name] = meta
    if rerouted:
        logger.warning(
            "Spatial datasets with T != %d are copied unchanged: %s",
            ref_t,
            sorted(rerouted.keys()),
        )
    return spatial, rerouted


def build_dataset_plan(
    config: CoarseGrainConfig,
    found_datasets: dict[str, DatasetMetaData],
) -> DatasetPlan:
    """
    Sort the datasets of the input file into a plan.

    The plan drops the vorticity from the spatial group, because the output recomputes
    it. It keeps the spatial datasets that have the longest time axis and copies the
    others unchanged.

    Args:
        config: The coarse-graining settings.
        found_datasets: Metadata of the datasets to sort, by path.

    Returns:
        The plan, with the spatial reference shape and the resolved temporal factor.

    Raises:
        ValueError: If no spatial dataset remains after the vorticity, the constant
            images and the initial conditions are set aside.
            Also if the input holds a fluid fraction and the filter is not ``box``.
            Also if the input holds a fluid fraction for the time axis and none for
            ``initial_conditions/``.
    """
    dims = config.rollout_axes
    initial = {
        name: meta
        for name, meta in found_datasets.items()
        if name.startswith(f"{IC_ROOT}/") and meta.ndim == dims.ndim
    }
    datasets_initial = {
        name: meta
        for name, meta in initial.items()
        if name != f"{IC_ROOT}/{VORTICITY_DATASET}"
        and any(meta.shape[xi] > 1 for xi in dims.X)
    }
    datasets_spatial = {
        name: meta
        for name, meta in found_datasets.items()
        if meta.ndim == dims.ndim and name not in initial
    }

    vorticity_name = VORTICITY_DATASET
    if vorticity_name in datasets_spatial:
        logger.info(
            "Dropping %r from the filter plan; vorticity is recomputed from velocity.",
            vorticity_name,
        )
        del datasets_spatial[vorticity_name]
        found_datasets = {
            name: meta
            for name, meta in found_datasets.items()
            if name != vorticity_name
        }

    datasets_constant = {
        name: meta
        for name, meta in datasets_spatial.items()
        if all(meta.shape[xi] == 1 for xi in dims.X)
    }
    for name in datasets_constant:
        del datasets_spatial[name]

    datasets_spatial, time_mismatch_other = _split_spatial_by_dominant_time(
        datasets_spatial, dims
    )

    ref_name, ref_meta = max(
        datasets_spatial.items(),
        key=lambda kv: (kv[1].shape[dims.T], kv[0]),
    )
    ref_shape = ref_meta.shape
    time_steps = ref_shape[dims.T]
    logger.info(
        "Spatial reference: %r shape=%s (T=%s)", ref_name, ref_shape, time_steps
    )

    datasets_1d_time = {
        name: meta
        for name, meta in found_datasets.items()
        if meta.ndim == 1 and meta.shape[0] == time_steps
    }
    other_datasets = {
        name: meta
        for name, meta in found_datasets.items()
        if name not in datasets_spatial
        and name not in datasets_1d_time
        and name not in datasets_constant
        and name not in datasets_initial
        and name != f"{IC_ROOT}/{VORTICITY_DATASET}"
    }
    other_datasets.update(time_mismatch_other)

    fluid_fraction = initial_fluid_fraction = None
    fine_geometry: list[str] = []
    if config.fluid_fraction is not None:
        fluid_fraction = found_datasets.get(
            grouped_disk_path(OBSTACLES_DISK_GROUP, config.fluid_fraction)
        )
        initial_fluid_fraction = found_datasets.get(
            f"{IC_ROOT}/"
            + grouped_disk_path(OBSTACLES_DISK_GROUP, config.fluid_fraction)
        )
    if fluid_fraction is not None:
        if config.filter != "box":
            raise ValueError(
                f"{config.effective_input_file} holds a fluid fraction, and a "
                f"{config.filter!r} filter does not average over the fluid of a cell: "
                "use filter=box, or set fluid_fraction to null."
            )
        if datasets_initial and initial_fluid_fraction is None:
            raise ValueError(
                f"{config.effective_input_file} holds a fluid fraction for its time axis "
                f"but none for {IC_ROOT}/, whose fields would be averaged over the "
                "whole cell: write it there too, or set fluid_fraction to null."
            )
        fine_geometry = [
            name
            for name in other_datasets
            if name.startswith(
                (
                    f"{OBSTACLES_DISK_GROUP}/",
                    f"{IC_ROOT}/{OBSTACLES_DISK_GROUP}/",
                    f"{GEOMETRY_DISK_GROUP}/",
                )
            )
        ]
        for name in fine_geometry:
            del other_datasets[name]

    fine_spatial = tuple(ref_shape[axis] for axis in dims.X)
    geometry_masks = [
        name
        for name, meta in other_datasets.items()
        if name.startswith(f"{GEOMETRY_DISK_GROUP}/")
        and meta.dtype == "uint8"
        and meta.shape == fine_spatial
    ]
    for name in geometry_masks:
        del other_datasets[name]
    history_prefix = f"{GEOMETRY_DISK_GROUP}/history/"
    geometry_history = [
        name
        for name, meta in other_datasets.items()
        if name.startswith(history_prefix)
        and (name == f"{history_prefix}slot" or meta.shape[1:] == fine_spatial)
    ]
    for name in geometry_history:
        del other_datasets[name]

    temporal_factor = (
        max(
            1,
            round(ref_shape[dims.X[-1]] / float(config.targets_spatial[-1])),
        )
        if config.temporal_factor == "auto"
        else config.temporal_factor
    )

    available = set(datasets_spatial) | set(other_datasets)
    velocity_name = VELOCITY_DATASET if VELOCITY_DATASET in available else None

    logger.info("Spatial datasets: %s", list(datasets_spatial))
    logger.info("1D time datasets: %s", list(datasets_1d_time))
    if datasets_constant:
        logger.info("Constant-image datasets: %s", list(datasets_constant))
    if other_datasets:
        logger.info("Copied unchanged: %s", list(other_datasets))
    if geometry_masks:
        logger.info("Geometry masks, coarsened by block extremum: %s", geometry_masks)
    if geometry_history:
        logger.info("Geometry history, coarsened in space and time")
    if fluid_fraction is not None:
        logger.info(
            "Averaging over the fluid (%r); dropping fine geometry: %s",
            fluid_fraction.name,
            fine_geometry,
        )
    logger.info(
        "dims=%s temporal_factor=%s filter=%s",
        "|".join(dims.names),
        temporal_factor,
        config.filter,
    )

    return DatasetPlan(
        datasets_spatial=datasets_spatial,
        datasets_constant=datasets_constant,
        datasets_1d_time=datasets_1d_time,
        other_datasets=other_datasets,
        ref_shape=ref_shape,
        time_steps=time_steps,
        temporal_factor=temporal_factor,
        vorticity_name=vorticity_name,
        velocity_name=velocity_name,
        datasets_initial=datasets_initial,
        fluid_fraction=fluid_fraction,
        initial_fluid_fraction=initial_fluid_fraction,
        geometry_masks=geometry_masks,
        geometry_history=geometry_history,
    )

# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Run the coarse-graining of one rollout file with the backend that the config selects.

``coarse_grain_data`` scans the input rollout, builds the ``DatasetPlan``, checks the
recorded time slots and runs the hdf5 or the adios2 backend.

It is separate because it is the one entry point of the package and the only place that
chooses a backend. ``neurde.apps.coarse_grain`` and the package ``__init__`` import it.
"""

from __future__ import annotations

import numpy as np

from neurde.data.coarse_graining.classify import (
    DatasetPlan,
    build_dataset_plan,
    filter_datasets,
    select_datasets,
)
from neurde.data.coarse_graining.config import CoarseGrainConfig, coarse_grain_backend
from neurde.data.coarse_graining.ops.box import coarse_time_windows, window_frame
from neurde.data.coarse_graining.store.adios2 import run_adios2_backend
from neurde.data.coarse_graining.store.hdf5 import run_hdf5_backend, setup_io_paths
from neurde.data.coarse_graining.timing import log_timing
from neurde.io.rollout.layout import time_disk_path
from neurde.io.rollout.read.file import open_rollout_file
from neurde.logging import NeurdeProcessLog

logger = NeurdeProcessLog(__name__)


def require_recorded_windows(
    config: CoarseGrainConfig, plan: DatasetPlan, recorded: np.ndarray
) -> None:
    """
    Check that each coarse window has a recorded frame to read.

    A thinned rollout leaves time slots unrecorded. A time reduction needs, in every
    window, the frame it picks for ``last`` and ``center``, or any recorded frame for
    ``mean``. The mean skips the unrecorded frames only on the hdf5 backend with a local
    scheduler.

    Args:
        config: The coarse-graining settings.
        plan: The dataset plan. Its ``temporal_factor`` sets the window length.
        recorded: One entry for each fine time step, True where the step is recorded.

    Raises:
        ValueError: If ``time_method`` is ``mean`` and the backend is not hdf5 or the
            scheduler is ``mpi``. Also if a window has no recorded frame to read.
    """
    method = config.time_method
    if method == "mean" and (
        config.io.backend.lower() != "hdf5" or config.scheduler == "mpi"
    ):
        raise ValueError(
            "averaging a rollout with unrecorded time slots needs the hdf5 backend "
            "and a local scheduler"
        )
    windows = coarse_time_windows(
        len(recorded),
        plan.temporal_factor,
    )
    missing = [
        k
        for k, window in enumerate(windows)
        if not (
            recorded[window].any()
            if method == "mean"
            else recorded[
                window.start + window_frame(window.stop - window.start, method)
            ]
        )
    ]
    if missing:
        raise ValueError(
            f"{config.effective_input_file}: coarse frames {missing[:5]} have no "
            f"recorded step to read with time_method={method!r} "
            f"(temporal_factor={plan.temporal_factor}); use a temporal_factor that is "
            "a multiple of io.save_every_n"
        )


def coarse_grain_data(config: CoarseGrainConfig) -> None:
    """
    Coarse-grain the input rollout of a config and write the output.

    The function skips the run when ``skip_existing`` is set and the output exists. It
    raises ``ValueError`` for an unsupported ``io.backend``, and for a fluid fraction
    with a backend other than hdf5 or with the ``mpi`` scheduler.

    Args:
        config: The coarse-graining settings.
    """
    with log_timing(
        logger,
        "total",
        input=config.effective_input_file,
        output=config.output_file_path,
    ):
        _coarse_grain_data(config)


def _coarse_grain_data(config: CoarseGrainConfig) -> None:
    setup_io_paths(config)
    if config.skip_existing and config.output_file_path.exists():
        logger.info(
            "skip_existing: output already present at %s", config.output_file_path
        )
        return
    backend = coarse_grain_backend(config.io)
    with log_timing(logger, "scan", input=config.effective_input_file):
        with open_rollout_file(config.effective_input_file, backend="auto") as fin:
            names = select_datasets(config.datasets, config.ignore_datasets, fin)
            found = filter_datasets(fin, names, raise_if_none=True)
            plan = build_dataset_plan(config, found)
            index_path = time_disk_path("time_index")
            if index_path in fin:
                recorded = np.isfinite(np.asarray(fin[index_path][:]))
                plan.unrecorded_slots = not recorded.all()
                if plan.unrecorded_slots and plan.temporal_factor > 1:
                    require_recorded_windows(config, plan, recorded)

    if plan.fluid_fraction is not None and (
        backend != "hdf5" or config.scheduler == "mpi"
    ):
        raise ValueError(
            "averaging over the fluid of a cell is written for the hdf5 backend on a "
            "local scheduler; set fluid_fraction to null to average plainly."
        )

    with log_timing(
        logger,
        "process-and-finalize",
        temporal_factor=plan.temporal_factor,
        scheduler=config.scheduler,
        filter=config.filter,
    ):
        if backend == "adios2":
            run_adios2_backend(config, plan)
        else:
            run_hdf5_backend(config, plan)

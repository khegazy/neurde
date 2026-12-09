# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Rollout files a test writes to read back.

`written_rollout` is the one door: the production driver (`generate_data_from_run_config`,
for any solver family) writes the file, so what a reader or a writer test sees is what
a simulation leaves on disk.
`interrupted_rollout` / `resumed_rollout` drive a real stop (Slurm walltime preempt) and a
real resume from ``sim_checkpoints``. `write_rollout` / `write_units_rollout` are the
smaller hand-fed files for the layout and units tests that pin one attribute.
"""

from __future__ import annotations

import json
import shutil
from collections.abc import Mapping, Sequence
from pathlib import Path

import h5py
import numpy as np
import pytest
import torch
from neurde.checkpoints.simulation import SimulationCheckpoints
from neurde.config.common.discretization import DiscretizationConfig
from neurde.config.common.rollout_backends import PersistentRolloutBackend
from neurde.config.run_models import NeurdeRunConfig
from neurde.io.dataset.layout import (
    TIER_DIR,
    rollout_filename,
)
from neurde.io.dataset.paths import simulation_rollout_path
from neurde.io.rollout.attrs import CHARACTERISTIC_SCALES_ATTR, UNITS_ATTR
from neurde.io.rollout.contract import TIME_SERIES_DISK_GROUPS
from neurde.io.rollout.layout import discretization_for_rollout_export
from neurde.io.rollout.write import (
    write_grouped_rollout_file,
    write_paired_forecast_file,
)
from neurde.logging.trackers.base import ExperimentTracker
from neurde.runtime.distributed.process import make_process_config
from neurde.simulation.run_from_config import generate_data_from_run_config
from neurde.solver.base import BaseSolver
from tests.support.cases import compose_case
from tests.support.contexts import grid_config
from tests.support.externals import slurm_expires_after_steps

STEPS = 4
DT_PHYSICAL = 2.0e-2


def write_rollout(directory: Path, *, with_convection: bool) -> Path:
    """A four-step rollout file with the physical clock and, if asked, the convective
    one."""
    time_convection = (
        np.arange(STEPS, dtype=np.float64) / 10.0 if with_convection else None
    )
    return write_grouped_rollout_file(
        directory / "rollout.h5",
        backend="hdf5",
        discretization=grid_config((4, 4)),
        observables={"density": np.ones((1, 1, STEPS, 4, 4), dtype=np.float64)},
        dists={},
        time=np.arange(STEPS, dtype=np.float64) * DT_PHYSICAL,
        time_index=np.arange(STEPS, dtype=np.int64),
        time_convection=time_convection,
    )


def write_forecast_rollout(
    directory: Path,
    *,
    pred: Mapping[str, np.ndarray],
    target: Mapping[str, np.ndarray] | None = None,
    steps: Sequence[int] = (1, 5, 10),
    clocks: Mapping[str, np.ndarray] | None = None,
    name: str = "forecast_t0-0.h5",
) -> Path:
    """
    A paired forecast file, written by the production paired writer as the eval leaves
    it.

    *pred* and *target* map an observable to its ``(1, C, len(steps), *grid)`` series in
    physical ``(x, y)`` order; a field with no entry in *target* has no target leaf.
    *clocks* maps ``time`` / ``time_convection`` to one value per record step.
    """
    arrays: dict[str, np.ndarray] = {
        "time/time_index": np.asarray(steps, dtype=np.int64)
    }
    for side, series in (("pred", pred), ("target", target or {})):
        for field, values in series.items():
            arrays[f"observables/{field}/{side}"] = np.asarray(values)
    for clock, values in (clocks or {}).items():
        arrays[f"time/{clock}"] = np.asarray(values, dtype=np.float64)
    grid = next(iter(pred.values())).shape[3:]
    return write_paired_forecast_file(
        directory / name,
        arrays=arrays,
        backend="hdf5",
        discretization=discretization_for_rollout_export(grid, len(steps)),
    )


def write_units_rollout(
    directory: Path,
    solver: BaseSolver,
    discretization: DiscretizationConfig,
    *,
    q: int = 9,
) -> Path:
    """
    A two-step rollout file on *discretization* stamped with *solver*'s units.

    The file a downstream run reloads from: the production grouped writer, then the
    two attributes the recorder adds from the solver (its units metadata and its
    characteristic scales). The values are constant fields, since what is read back is
    the metadata; *q* is the velocity-set size of the two populations ``F`` and ``Feq``.
    """
    spatial = [int(n) for n in discretization.spatial.grid or ()]
    path = write_grouped_rollout_file(
        directory / "rollout.h5",
        backend="hdf5",
        discretization=discretization,
        observables={
            "density": np.ones((1, 1, 2, *spatial)),
            "velocity": np.ones((1, len(spatial), 2, *spatial)),
            "pressure": np.ones((1, 1, 2, *spatial)),
        },
        dists={"F": np.ones((1, q, 2, *spatial)), "Feq": np.ones((1, q, 2, *spatial))},
        time=np.arange(2, dtype=np.float64),
        time_index=np.arange(2, dtype=np.int64),
    )
    with h5py.File(path, "a") as handle:
        handle.attrs[UNITS_ATTR] = json.dumps(solver.context.units_metadata())
        scales = solver.context.units.conversion.characteristic_scales
        if scales is not None:
            handle.attrs[CHARACTERISTIC_SCALES_ATTR] = json.dumps(dict(scales))
    return path


def tier_slot(
    directory: Path,
    tier: str | int,
    grid: Sequence[int],
    *,
    backend: PersistentRolloutBackend = "hdf5",
) -> Path:
    """
    A real grouped rollout of *grid* in the slot ``tiers/<tier>/`` of the simulation
    directory *directory*.

    The production grouped writer lays the file (or ADIOS2 ``.bp`` stream) down where a
    simulation or a coarse-graining leaves the tier, stamping the ``discretization``
    the dataset resolver reads the spatial shape from. Two time frames of a constant
    density: what a resolver looks at is the slot and its grid, not the values.
    """
    spatial = [int(n) for n in grid]
    return write_grouped_rollout_file(
        directory / TIER_DIR / str(tier) / rollout_filename(backend),
        backend=backend,
        discretization=grid_config(spatial),
        observables={"density": np.ones((1, 1, 2, *spatial), dtype=np.float64)},
        dists={},
        time=np.arange(2, dtype=np.float64),
        time_index=np.arange(2, dtype=np.int64),
    )


IOOverrides = Mapping[str, str | int | float | bool]
"""``io.<key>`` settings of a written rollout, as ``{key: value}``."""


def _run_for_writing(
    case: str,
    overrides: tuple[str, ...],
    *,
    tmp_path: Path,
    steps: int,
    backend: str,
    io: IOOverrides | None,
) -> NeurdeRunConfig:
    """
    The composed run that writes under *tmp_path*: sync writer, *steps* steps.

    Equilibria are recorded unless *io* says otherwise: the tests that read a file feed
    what it holds to a loss or a plot and compare to what they wrote, and a test that
    is about leaving them out (or rebuilding them) states ``record_equilibria``.
    """
    io_overrides = {"async_writer": False, "record_equilibria": True, **(io or {})}
    return compose_case(
        case,
        [
            "io.save_results=true",
            f"io.backend={backend}",
            *(
                f"++io.{key}={str(value).lower()}"
                for key, value in io_overrides.items()
            ),
            f"paths.data_root={tmp_path}",
            f"case.discretization.temporal.grid={steps}",
            *overrides,
        ],
    )


def simulate(
    run_cfg: NeurdeRunConfig,
    *,
    tracker: ExperimentTracker | None = None,
    compile: bool = False,
) -> Path:
    """
    Run the production simulate driver for *run_cfg* on one CPU process, compiled when
    *compile* says so.

    With the default composed run nothing is written (``io.save_results=false``) and the
    return value is only where a file would have gone. *tracker* is what the run reports its metrics to
    (`tests.support.externals.RecordingTracker`); its log lines reach ``caplog``.

    The driver sets torch's default dtype from ``precision.dtype`` for its process; a session
    fixture that runs it would hand every later test on the worker that dtype, where the
    per-test fixture only restores what it found, so it is put back here.
    """
    process_config = make_process_config(
        device=torch.device("cpu"), rank=0, world_size=1, is_distributed=False
    )
    previous = torch.get_default_dtype()
    try:
        generate_data_from_run_config(
            run_cfg, process_config, compile=compile, tracker=tracker
        )
    finally:
        torch.set_default_dtype(previous)
    return rollout_path_of(run_cfg)


def rollout_path_of(run_cfg: NeurdeRunConfig) -> Path:
    """Where the driver puts *run_cfg*'s full-tier rollout file."""
    return simulation_rollout_path(run_cfg)


def written_rollout(
    case: str,
    *overrides: str,
    tmp_path: Path,
    steps: int,
    backend: str = "hdf5",
    io: IOOverrides | None = None,
) -> Path:
    """
    The rollout file a real simulation of *case* writes under *tmp_path*.

    The production driver runs *steps* steps (``case.discretization.temporal.grid``;
    an adaptive case stops at its own target) with the synchronous writer unless *io*
    says otherwise; *io* is ``{key: value}`` for ``io.<key>`` overrides and *overrides*
    are any further Hydra overrides (a small ``case.discretization.spatial.grid=[..]``).
    Returns the ``rollout.h5`` (or ``rollout.bp``) path; its sibling
    (``sim_checkpoints``) is the run's.
    """
    return simulate(
        _run_for_writing(
            case, overrides, tmp_path=tmp_path, steps=steps, backend=backend, io=io
        )
    )


def interrupted_rollout(
    case: str,
    *overrides: str,
    tmp_path: Path,
    stop_at: int,
    steps: int,
    backend: str = "hdf5",
    io: IOOverrides | None = None,
) -> Path:
    """
    A rollout of *steps* steps that a Slurm walltime preempt stops after *stop_at* of
    them.

    The run writes its interrupted file and a simulation checkpoint under
    ``sim_checkpoints``; `resumed_rollout` continues it. Slurm is external, so the fake
    is `tests.support.externals.slurm_expires_after_steps`.
    """
    return resumed_rollout(
        case,
        *overrides,
        tmp_path=tmp_path,
        steps=steps,
        backend=backend,
        io=io,
        stop_at=stop_at,
    )


def resumed_rollout(
    case: str,
    *overrides: str,
    tmp_path: Path,
    steps: int,
    backend: str = "hdf5",
    io: IOOverrides | None = None,
    stop_at: int | None = None,
) -> Path:
    """
    The same run as `interrupted_rollout`, resumed from its newest ``sim_checkpoints``.

    Pass the same *case*, *overrides*, *steps* and *io*: the simulation directory is
    keyed by the composed config, so only an identical run finds the checkpoint. With
    *stop_at* the resumed segment is itself preempted after that many of its own steps,
    which is how a chain of three jobs is made; without it the rollout runs to its end.
    With no checkpoint to find, this is simply a first segment.
    """
    run_cfg = _run_for_writing(
        case, overrides, tmp_path=tmp_path, steps=steps, backend=backend, io=io
    )
    if stop_at is None:
        return simulate(run_cfg)
    with pytest.MonkeyPatch.context() as patch:
        slurm_expires_after_steps(patch, stop_at)
        return simulate(run_cfg)


def simulation_checkpoint_of(rollout: Path) -> Path:
    """
    The newest simulation checkpoint the run that wrote *rollout* left behind.

    The simulation's directory is two levels above the ``tiers/full`` slot of the
    rollout file.
    """
    found = SimulationCheckpoints.in_simulation(
        rollout.parents[2], rank=0, world_size=1
    ).latest()
    assert found is not None, f"no simulation checkpoint beside {rollout}"
    return found


def rollout_copy(path: Path, destination: Path) -> Path:
    """A private copy of *path* at *destination*, for a test that mutates the file."""
    shutil.copyfile(path, destination)
    return destination


def time_series_datasets(handle: h5py.File) -> dict[str, h5py.Dataset]:
    """
    Every dataset of *handle* under a time-series group of the rollout layout.

    Keyed by path (``observables/density``, ``time/time``, ...): the datasets the
    writer sizes along the time axis, and so the ones a grow or a trim may touch;
    ``geometry/`` and ``initial_conditions/`` are not among them.
    """
    found: dict[str, h5py.Dataset] = {}

    def visit(name: str, node: h5py.Dataset | h5py.Group) -> None:
        if isinstance(node, h5py.Dataset) and name.split("/")[0] in (
            TIME_SERIES_DISK_GROUPS
        ):
            found[name] = node

    handle.visititems(visit)
    return found


def time_axis_length(dataset: h5py.Dataset) -> int:
    """Length of *dataset*'s time axis: axis 0 of a series, axis 2 of a field."""
    return int(dataset.shape[0] if dataset.ndim <= 2 else dataset.shape[2])


def in_memory_copy(path: Path) -> h5py.File:
    """
    *path* opened read-write in memory: edits are made and thrown away, never saved.

    For a property test that grows and trims one real rollout many times.
    """
    return h5py.File(path, "r+", driver="core", backing_store=False)

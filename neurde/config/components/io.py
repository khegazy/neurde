# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Define IOConfig, the ``io:`` block of rollout backend, cadence and writer settings.

The recorders and every backend in :mod:`neurde.io` read it. It is a separate file so
that the config layer holds the block and its defaults.
"""

from __future__ import annotations

from typing import Annotated, Any

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from neurde.config.common.rollout_backends import (
    RolloutBackend,
    rollout_backend_registration,
)

from .async_drain import AsyncDrainConfig


class IOConfig(BaseModel):
    """
    The ``io:`` block: rollout backends, async queue, compression and viz sidecars.

    The nested mappings ``adios2`` and ``viz`` keep the shape of a mapping. Backend and
    viz code can then evolve without a new model for each leaf. The model forbids
    unknown top-level ``io.*`` keys.
    """

    model_config = ConfigDict(extra="forbid")

    # The rollout file format: `hdf5`, `adios2` or a backend that a plugin registers
    # (`register_rollout_backend`). `auto` infers it from the output path when one is
    # given and gives `hdf5` otherwise.
    backend: RolloutBackend = "hdf5"
    # The save cadence in accepted steps, at least 1. The run records step 1, every
    # multiple of it and the last step. `1` records every step.
    save_every_n: int = 1
    save_burst: int = 1
    """
    The number of consecutive steps that each save records.

    A save records the ``save_burst`` steps that end on every ``save_every_n``-th step.
    Step 1 and the last step are always recorded. ``1`` records single steps. A
    stabilizer label belongs to the step after its input, so a run thinned for stabilizer
    training records bursts of at least 2. A solver rollout of ``k`` steps trains from a
    burst of ``k + 1``. The value is at most ``save_every_n``.
    """
    # When false, the run computes only. It writes no rollout and creates no directory
    # under `paths.data_root`.
    save_results: bool = True
    record_equilibria: bool = True
    """
    Write the equilibria (``Feq``, ``Geq``) beside the populations.

    When true, the equilibria are half of what a lattice rollout writes. Training reads
    them and does not recompute them. A Levermore ``Geq`` is a Newton solve per cell.
    When false, the rollout saves disk space. A dataset then rebuilds the equilibria
    from the observables where it reads them
    (:class:`~neurde.data.rollout.equilibrium_reconstruction.EquilibriumReconstructor`).
    """
    # Write the populations (`F`, `G`) beside the equilibria. A dataset that trains on
    # the populations refuses a file without them.
    record_populations: bool = True
    # Requires runtime_logging.store_cell_maps. The values are uint8 (max_iterations <= 255).
    record_cell_maps: bool = False
    # Write HDF5 from a background thread, which overlaps the IO with the steps. Serial
    # HDF5 only, so `parallel_hdf5` turns it off.
    async_writer: bool = True
    # Write HDF5 with MPI collective IO. It turns off the async writer.
    parallel_hdf5: bool = False
    # Give HDF5 datasets a NaN fill value. When false, a slot that was never written
    # reads `0.0`. The fill slows dataset creation on some parallel HDF5 builds. The
    # presets under `configs/io` set it to true.
    use_fill_value: bool = False
    # The HDF5 chunk compression: `gzip` (or `deflate`) or `blosc2`. `None` stores the
    # chunks uncompressed. The `adios2` backend ignores it.
    compression: str | None = None
    # The level of the `compression` codec, 0 to 9. For gzip 0 is the fastest and 9 the
    # strongest. For Blosc2 level 0 stores the data uncompressed. `None` selects 4 for
    # gzip and 1 for Blosc2. The rollout writer and coarse graining read it alike.
    compression_level: int | None = None
    # The fraction of host RAM, taken from `async_queue_memory_basis`, that the async
    # queue holds. The depth is that budget over the size of the first snapshot. `None`
    # or 0 uses a fixed depth. The presets under `configs/io` set it to 0.70.
    async_queue_memory_fraction: float | None = 0.12
    # The RAM that `async_queue_memory_fraction` takes: `total` is the installed RAM,
    # any other value is the RAM available now.
    async_queue_memory_basis: str = "available"
    # With memory sizing it caps the computed depth, and `-1` sets no cap. Without
    # memory sizing it is the fixed depth, and `-1` selects 4. A positive value is at
    # least 2.
    async_queue_depth: int = -1
    # The cap on the depth of the coarse-graining slab queue, at least 2. `None` takes
    # `async_queue_depth` as the cap when the queue is sized by memory and that depth is
    # 2 or more. The rollout writer ignores it.
    async_queue_memory_cap: int | None = None
    # The seconds that one put on a full queue waits. The writer then checks for a
    # shutdown, the walltime and a failed worker, and tries again.
    async_put_timeout_s: float = 30.0
    staging_depth: Annotated[int, Field(ge=0)] = 8
    """
    The number of snapshots that wait for an async HDF5 writer in reusable host buffers.

    The buffers are pinned for a device run. A snapshot then copies into memory that
    already exists, and a device tensor is copied without blocking the step. The depth
    bounds the writer's queue. A snapshot taken while all buffers are in use is cloned
    into fresh memory. ``0`` clones every snapshot into fresh memory and sizes the queue
    by ``async_queue_memory_fraction`` alone.
    """
    # The estimate of the drain time of the writer, which decides when a SLURM job stops
    # integrating early.
    async_drain: AsyncDrainConfig = Field(default_factory=AsyncDrainConfig)
    # Debug switch. It synchronizes the CUDA device at each stage of the halo-exchange
    # step and prints the rank and the stage to stderr. Off CUDA it does nothing.
    dd_stage_sync_debug: bool = False
    # A finite-volume gather reserves the time slots from a CFL estimate of the step count. When
    # false, it reserves the step cap. The axis grows only when `expandable_time_axis`
    # is also true.
    adaptive_time_slots: bool = True
    # Shrink the time axis to the slots written when a rollout ends before its reserved
    # slots.
    trim_unused_time_slots: bool = True
    # Rewrite the file after a trim that freed slots, so its size on disk matches the
    # retained slots.
    compact_after_trim: bool = True
    # Give the file a resizable time axis. It grows when the run needs more slots than
    # reserved, and only with `adaptive_time_slots`.
    expandable_time_axis: bool = True
    # The Blosc2 codec: `blosclz`, `lz4`, `lz4hc`, `zlib` or `zstd`. `None` selects
    # `zstd`, in the rollout writer and in coarse graining. Only `compression: blosc2`
    # reads it.
    blosc2_cname: str | None = None
    # The Blosc2 pre-filter: `shuffle`, `byte_shuffle`, `bitshuffle`, `none`, `nofilter`
    # or `delta`. `None` lets `compression_shuffle` choose.
    blosc2_filters: str | None = None
    # The threads of the Blosc2 filter. `None` takes the usable CPUs, at most 8. A value
    # below 1 changes nothing.
    blosc2_nthreads: int | None = None
    # Add the HDF5 shuffle filter before gzip. For Blosc2 it selects the byte shuffle
    # pre-filter unless `blosc2_filters` is set.
    compression_shuffle: bool = True
    # The settings of the ADIOS2 backend, such as `engine`, `put_mode`, `use_gpu_put`
    # and `parameters`. `None` is an empty mapping. The HDF5 backend ignores it.
    adios2: dict[str, Any] | None = None
    # ``io.viz.vtkhdf_sidecar`` and related knobs (see vtkhdf_sidecar.py).
    viz: dict[str, Any] | None = None

    @field_validator("compression", mode="before")
    @classmethod
    def _normalize_compression(cls, value: object) -> str | None:
        if value is None or value is False:
            return None
        text = str(value).strip().lower()
        if text in ("", "null", "none", "false", "off"):
            return None
        return text

    @field_validator("backend", mode="before")
    @classmethod
    def _normalize_backend(cls, value: object) -> str:
        name = str(value).strip().lower()
        if name != "auto":
            # Refuses a name that no backend registered, listing the ones that did.
            rollout_backend_registration(name)
        return name

    @field_validator("blosc2_cname", "blosc2_filters", mode="before")
    @classmethod
    def _normalize_optional_string(cls, value: object) -> str | None:
        if value is None:
            return None
        text = str(value).strip().lower()
        if text in ("", "null", "none"):
            return None
        return text

    @field_validator("async_queue_depth")
    @classmethod
    def _validate_async_queue_depth(cls, value: int) -> int:
        if value == -1:
            return -1
        if value < 2:
            raise ValueError("async_queue_depth must be -1 or an integer >= 2.")
        return value

    @field_validator("async_queue_memory_fraction", mode="before")
    @classmethod
    def _normalize_async_queue_memory_fraction(cls, value: object) -> float | None:
        if not isinstance(value, (int, float, str)) or value is False:
            return None
        try:
            fraction = float(value)
        except ValueError:
            return None
        return None if fraction <= 0.0 else fraction

    @field_validator("async_queue_memory_cap")
    @classmethod
    def _validate_async_queue_memory_cap(cls, value: int | None) -> int | None:
        if value is None:
            return None
        return max(2, value)

    @model_validator(mode="after")
    def _burst_fits_in_its_period(self) -> IOConfig:
        """A burst is ``save_burst`` of the ``save_every_n`` steps of a period."""
        if not 1 <= self.save_burst <= max(1, self.save_every_n):
            raise ValueError(
                f"io.save_burst must be between 1 and io.save_every_n "
                f"({self.save_every_n}), got {self.save_burst}"
            )
        return self

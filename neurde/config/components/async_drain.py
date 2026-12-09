# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Define AsyncDrainConfig, the ``io.async_drain`` settings of the drain estimate.

The estimate of the rollout writer's drain time decides when a SLURM job stops
integrating early. This file is separate because
:mod:`neurde.io.common.async_drain_settings` and :mod:`neurde.simulation.walltime` read
it, and IOConfig embeds it.
"""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field


class AsyncDrainConfig(BaseModel):
    """
    The drain estimate and the graceful-stop settings of SLURM (``io.async_drain``).

    The HDF5 backend uses the depth of the pending async queue. The ADIOS2 backend uses
    one in-flight BP5 EndStep flush.
    """

    model_config = ConfigDict(extra="forbid")

    # --- robust drain rate (preempt estimate) ---
    window: int = Field(
        default=64,
        ge=2,
        description="Ring buffer of recent per-write / EndStep finalize wall times.",
    )
    # The factor on the mean write time that caps the 95th-percentile write time once
    # ``min_writes`` writes complete.
    rate_cap_mult: float = Field(
        default=4.0,
        gt=0.0,
        description="Cap robust rate at cumulative_mean * this factor.",
    )
    # The upper bound of the drain estimate, in seconds.
    estimate_cap_s: float = Field(
        default=1800.0,
        gt=0.0,
        description="Hard upper bound on estimated async drain seconds.",
    )
    # The number of completed writes before the estimate uses the 95th-percentile write
    # time. Before that it uses the cumulative mean.
    min_writes: int = Field(
        default=32,
        ge=0,
        description="Ignore spike-sensitive stats until this many writes complete.",
    )
    # The lowest write time per item that the estimate uses, in seconds. It is also the
    # mean before the first write.
    floor_s_per_item: float = Field(
        default=0.001,
        gt=0.0,
        description="Minimum per-item seconds used during warmup / rate floor.",
    )
    # The weight of the newest write time in the moving average, clamped to 0.01 to 1.
    # The logs report the average and the preempt estimate ignores it.
    ewma_alpha: float = Field(
        default=0.2,
        gt=0.0,
        le=1.0,
        description="EWMA alpha for logging only (not used for preempt estimate).",
    )

    # --- SLURM preempt ---
    walltime_preempt: bool = Field(
        default=True,
        description="Stop integrating early when remaining SLURM time < drain budget.",
    )
    # The seconds that the preempt threshold adds to the drain estimate and one step
    # time. The job stops integrating when the Slurm time left falls to the sum.
    margin_s: float = Field(
        default=240.0,
        ge=0.0,
        description="Fixed headroom added to the drain and step estimates.",
    )

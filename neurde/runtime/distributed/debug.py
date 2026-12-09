# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Stage markers and CUDA synchronization for debugging a decomposed run.

``DdStageSync`` synchronizes the local CUDA device and prints a rank-tagged marker to
stderr when decomposition debugging is on. It does not wait for other ranks. Its only
importer is ``neurde.solver.base.solver``. The solver carries one because the stages it
marks lie inside the step. A rollout switches it on, because debugging is a
property of the invocation and not of the physics.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass

import torch

from neurde.runtime.distributed.process import ProcessConfig


def _dd_sync_debug_barrier(
    *,
    stage: str,
    enabled: bool,
    device: torch.device | str | None,
    process_config: ProcessConfig | None = None,
) -> None:
    """
    Synchronize the CUDA device and print a stage marker, when debugging is on.

    The function uses ``print(..., flush=True)`` because the root process logger fires
    on the master only, and triangulation needs flushed markers from all ranks. It
    prints the failing stage and re-raises when the synchronization fails.
    """
    if not enabled:
        return
    if device is None:
        return
    dev = device if isinstance(device, torch.device) else torch.device(device)
    if dev.type != "cuda":
        return

    rank = process_config.rank if process_config is not None else None
    rank_str = f"rank={rank}" if rank is not None else "rank=?"

    try:
        torch.cuda.synchronize(dev)
    except Exception as exc:  # debug aid: report the failing stage, then re-raise
        print(
            f"[dd-sync-debug] {rank_str} {stage} SYNC_ERROR: {exc!r}",
            flush=True,
            file=sys.stderr,
        )
        raise
    print(f"[dd-sync-debug] {rank_str} {stage}", flush=True, file=sys.stderr)


@dataclass(slots=True)
class DdStageSync:
    """
    The stage markers of one step, for debugging a decomposed run.

    A marker synchronizes the local CUDA device and prints the rank and the stage name
    to stderr. Nothing happens off CUDA or when ``enabled`` is false.

    Args:
        device: The device to synchronize. ``None`` or a non-CUDA device prints nothing.
        process_config: The config that supplies the rank in the marker. ``None`` prints
            ``rank=?``.
        enabled: Whether the markers are on.
    """

    device: torch.device | str | None = None
    process_config: ProcessConfig | None = None
    enabled: bool = False

    def stage(self, name: str) -> None:
        """
        Synchronize the device and print a marker for a stage, when enabled.

        Args:
            name: The label of the stage, printed in the marker.
        """
        _dd_sync_debug_barrier(
            stage=name,
            enabled=self.enabled,
            device=self.device,
            process_config=self.process_config,
        )


__all__ = ["DdStageSync"]

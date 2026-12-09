# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Size the bounded queue of an async writer from the memory of the host.

The HDF5 rollout writer and the coarse-graining slab writer share these functions, so
both size their queues by one rule. The functions read the ``io.async_queue_*`` fields
of :class:`~neurde.config.components.io.IOConfig`. The file is separate so that the two
writers need not import each other.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal

import psutil

from neurde.config.components.io import IOConfig
from neurde.logging.log_tags import LogTag

if TYPE_CHECKING:
    from neurde.logging.stdio import NeurdeProcessLog


def queue_depth_from_item_bytes(
    item_bytes: int,
    memory_fraction: float,
    *,
    basis: Literal["available", "total"] = "available",
    depth_cap: int | None = None,
    min_depth: int = 2,
) -> int:
    """
    Return how many payloads of ``item_bytes`` fit in a fraction of RAM.

    The rule matches the sizing of
    :class:`~neurde.io.rollout.backends.hdf5.async_writer.Hdf5AsyncWriter` when
    ``io.async_queue_memory_fraction`` is set. A cap below ``min_depth`` wins, down to a
    depth of 2.

    Args:
        item_bytes: The size of one queued payload, in bytes. A value below 1 counts as
            1.
        memory_fraction: The fraction of RAM that the queue can hold. A value of 0 or
            less returns ``max(min_depth, 2)``.
        basis: ``"total"`` takes the installed RAM. Any other value takes the RAM that
            is available now.
        depth_cap: The largest depth. ``None`` sets no cap.
        min_depth: The smallest depth. A value below 2 counts as 2.

    Returns:
        The depth of the queue, at least 2.
    """
    bytes_item = max(1, item_bytes)
    if memory_fraction <= 0.0:
        return max(min_depth, 2)
    b = basis.lower().strip()
    vm = psutil.virtual_memory()
    if b == "total":
        ram_bytes = float(vm.total)
    else:
        ram_bytes = float(vm.available)
    budget = ram_bytes * memory_fraction
    depth = int(budget // float(bytes_item))
    depth = max(min_depth, depth)
    if depth_cap is not None:
        depth = min(depth, depth_cap)
    return max(2, depth)


def memory_sizing_depth_cap_from_io(io_cfg: IOConfig) -> int | None:
    """
    Return the depth cap that ``io.async_queue_depth`` sets for memory sizing.

    The ``-1`` sentinel, meaning any negative depth, sets no cap.

    Args:
        io_cfg: The ``io:`` block.

    Returns:
        ``None`` when the depth is negative. Otherwise the depth, at least 2.
    """
    depth = io_cfg.async_queue_depth
    return None if depth < 0 else max(2, depth)


def positive_memory_fraction_from_io(io_cfg: IOConfig) -> float | None:
    """
    Return the memory fraction of the queue, or ``None`` when it is unset.

    Args:
        io_cfg: The ``io:`` block. Its config turns a fraction of 0 or less into
            ``None``.

    Returns:
        The value of ``io.async_queue_memory_fraction``.
    """
    return io_cfg.async_queue_memory_fraction


def fixed_async_queue_depth_from_io(
    io_cfg: IOConfig,
    *,
    default: int = 4,
    min_depth: int = 2,
) -> int:
    """
    Return the fixed depth of an async queue.

    Args:
        io_cfg: The ``io:`` block.
        default: The depth that replaces a negative ``io.async_queue_depth``.
        min_depth: The smallest depth.

    Returns:
        The configured depth, or ``default`` when the configured depth is negative,
        raised to at least ``min_depth``.
    """
    depth = io_cfg.async_queue_depth
    if depth < 0:
        depth = default
    return max(min_depth, depth)


def log_memory_sized_async_queue_depth(
    logger: NeurdeProcessLog,
    *,
    backend: str,
    queue_item_bytes: int,
    depth: int,
    io_cfg: IOConfig,
) -> None:
    """
    Log the queue depth that memory sizing chose.

    The function logs nothing when ``io.async_queue_memory_fraction`` is unset.

    Args:
        logger: The process logger that receives the line.
        backend: The backend name that the line shows.
        queue_item_bytes: The size of one snapshot, in bytes.
        depth: The resolved depth of the queue.
        io_cfg: The ``io:`` block that sized the queue.
    """
    frac = positive_memory_fraction_from_io(io_cfg)
    if frac is None:
        return
    basis = io_cfg.async_queue_memory_basis.lower()
    cap = memory_sizing_depth_cap_from_io(io_cfg)
    cap_suffix = f" (capped by io.async_queue_depth={cap})" if cap is not None else ""
    est_gib = depth * queue_item_bytes / (1024**3)
    logger.info(
        f"{LogTag.RECORD} {backend} async queue sized from memory: "
        f"io.async_queue_memory_fraction={frac:.4g}, "
        f"basis={basis}, ~{queue_item_bytes / 1024**2:.1f} MiB/snapshot "
        f"-> effective_depth={depth} (~{est_gib:.1f} GiB max queued payloads)"
        f"{cap_suffix}"
    )


def queue_depth_from_io_config(
    io_cfg: IOConfig,
    *,
    payload_bytes: int,
    min_depth: int = 2,
) -> int:
    """
    Resolve the async queue depth from an ``io`` block.

    The function sizes the queue from ``io.async_queue_memory_fraction`` when it is set,
    with :func:`queue_depth_from_item_bytes`. Otherwise it uses
    ``io.async_queue_depth``, with a default of 4.

    Args:
        io_cfg: The ``io:`` block.
        payload_bytes: The size of one queued payload, in bytes. A value below 1 counts
            as 1.
        min_depth: The smallest depth.

    Returns:
        The depth of the queue.
    """
    bytes_item = max(payload_bytes, 1)
    frac = positive_memory_fraction_from_io(io_cfg)
    if frac is not None:
        basis = io_cfg.async_queue_memory_basis.lower()
        mem_basis: Literal["available", "total"] = (
            "total" if basis == "total" else "available"
        )
        return queue_depth_from_item_bytes(
            bytes_item,
            frac,
            basis=mem_basis,
            depth_cap=memory_sizing_depth_cap_from_io(io_cfg),
            min_depth=min_depth,
        )
    return fixed_async_queue_depth_from_io(io_cfg, min_depth=min_depth)

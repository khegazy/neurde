# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Readers of host and CUDA memory in GiB, with a log line.

The file holds the readers of used and free memory and a log line of host and device
memory. The accumulation policy, the grad strategies and the training
loop all read memory the same way. This file gives them one reader. ``get_cpu_memory``
and ``get_cuda_memory`` serve ``get_used_memory`` and ``get_free_memory`` inside this
file.
"""

from __future__ import annotations

import psutil
import torch

from neurde.utils.device import get_device

GIB = 1024**3


def get_cpu_memory() -> tuple[float, float, float]:
    """
    Read the host memory in GiB.

    Returns:
        The tuple ``(used, free, total)``. ``free`` is the memory available to processes
        and ``used`` is ``total - free``.
    """
    mem = psutil.virtual_memory()
    free = mem.available / 1024**3
    total = mem.total / 1024**3
    return total - free, free, total


def get_cuda_memory(device: torch.device) -> tuple[float, float, float]:
    """
    Read the memory of a CUDA device in GiB.

    Args:
        device: The CUDA device.

    Returns:
        The tuple ``(cache_used, cache_free, total_free)``. ``cache_used`` is the memory
        that tensors hold in the PyTorch cache. ``cache_free`` is the cache memory that
        is reserved and unused. ``total_free`` is the free memory outside the cache,
        capped at the total minus the reserved memory, plus ``cache_free``.
    """
    mem_info = torch.cuda.mem_get_info(device)
    # Total memory on the GPU
    total_gpu = mem_info[1] / 1024**3
    # Memory that is free outside of the PyTorch cache
    free_gpu = mem_info[0] / 1024**3
    # Memory reserved for the PyTorch cache
    torch_cache = torch.cuda.memory_reserved(device) / 1024**3
    # Cache memory being used by tensors
    torch_cache_used = torch.cuda.memory_allocated(device) / 1024**3
    # Make sure free gpu memory (outside cache) is not too large
    if free_gpu > total_gpu - torch_cache:
        free_gpu = total_gpu - torch_cache
    # Cache memory that is free
    torch_cache_free = torch_cache - torch_cache_used
    # Total free amount of memory that can be used
    total_free = free_gpu + torch_cache_free

    return torch_cache_used, torch_cache_free, total_free


def get_used_memory(device: str | torch.device | None) -> float:
    """
    Return the memory in use on a device, in GiB.

    Args:
        device: A device name or object. ``None`` selects ``cuda`` when it is available
            and ``cpu`` otherwise.

    Returns:
        The host memory in use for a CPU device. For a CUDA device, the memory that
        tensors hold in the PyTorch cache.
    """
    device = get_device(device)
    if device.type == "cpu":
        used, free, total = get_cpu_memory()
        return used
    else:
        cache_used, cache_free, total_free = get_cuda_memory(device)
        return cache_used


def get_free_memory(device: str | torch.device | None) -> float:
    """
    Return the memory free on a device, in GiB.

    Args:
        device: A device name or object. ``None`` selects ``cuda`` when it is available
            and ``cpu`` otherwise.

    Returns:
        The host memory available for a CPU device. For a CUDA device, the free memory
        outside the PyTorch cache plus the free memory inside it.
    """
    device = get_device(device)
    if device.type == "cpu":
        used, free, total = get_cpu_memory()
        return free
    else:
        cache_used, cache_free, total_free = get_cuda_memory(device)
        return total_free


def memory_log_line(
    device: str | torch.device | None = None, label: str = "memory"
) -> str:
    """
    Read the host memory and, for a CUDA device, the GPU memory, as one line for a log.

    Values are in GiB. The line reads ``[label] system used X/Y GiB``. For a CUDA device
    it adds ``GPU used`` and ``torch alloc/reserved`` parts. The GPU ``used`` value
    includes all processes on the device, as the driver reports it. The line has no GPU
    part when *device* is ``None`` or not CUDA, or when CUDA is not available.

    Args:
        device: A device name or object, or ``None`` for the host only.
        label: The tag at the start of the line. Default ``memory``.

    Returns:
        The line, with parts joined by a semicolon.
    """
    vm = psutil.virtual_memory()
    parts = [f"[{label}] system used {vm.used / GIB:.2f}/{vm.total / GIB:.2f} GiB"]
    if device is not None:
        device = get_device(device)
        if device.type == "cuda" and torch.cuda.is_available():
            free_bytes, total_bytes = torch.cuda.mem_get_info(device)
            allocated = torch.cuda.memory_allocated(device)
            reserved = torch.cuda.memory_reserved(device)
            parts.append(
                f"GPU used {(total_bytes - free_bytes) / GIB:.2f}/"
                f"{total_bytes / GIB:.2f} GiB"
            )
            parts.append(
                f"torch alloc/reserved {allocated / GIB:.2f}/{reserved / GIB:.2f} GiB"
            )
    return "; ".join(parts)

# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Process configuration and start-up of a multi-rank run.

``ProcessConfig`` records the rank, device and launch metadata of one process. The
function ``init_process`` builds it from torchrun or Slurm environment variables.

The file is separate from ``collectives.py`` because it owns the start-up of the process
group and the mapping of ranks to devices. Most modules that need a rank, a device or
the master flag import ``ProcessConfig`` from it.
"""

from __future__ import annotations

import os
import re
import subprocess
from dataclasses import dataclass, replace
from typing import TypedDict, Unpack

import torch
import torch.distributed as dist

from neurde.runtime.distributed.collectives import process_group_ready
from neurde.runtime.distributed.layout import DomainDecomposition
from neurde.utils.device import get_device


@dataclass
class ProcessConfig:
    """
    The rank, device and launch metadata of one Neurde process.

    Args:
        is_distributed: Whether the process belongs to a multi-rank run.
        is_master: Whether the process is rank 0, or the only process.
        rank: The rank of the process.
        world_size: The number of ranks.
        device: The device the process computes on.
        seed_offset: The offset added to the base seed of the data samplers. It is the
            rank in a distributed run.
        cuda_device_index: The CUDA index of ``device``. ``torch.cuda.set_device``, the
            process group and ``DistributedDataParallel`` use it. ``None`` outside a
            distributed run and on a device that is not CUDA.
        backend: The name of the process-group backend. ``None`` outside a distributed
            run.
        domain_decomposition: The decomposition of the grid over the ranks, which
            ``build_solver`` builds the context with. ``None`` means one rank owns the
            whole grid.
    """

    is_distributed: bool
    is_master: bool
    rank: int
    world_size: int
    device: torch.device
    seed_offset: int = 0
    cuda_device_index: int | None = None
    backend: str | None = None
    domain_decomposition: DomainDecomposition | None = None


class ProcessConfigOverrides(TypedDict, total=False):
    """
    The :class:`ProcessConfig` fields that :func:`make_process_config` can override.

    Attributes:
        is_distributed: Replaces ``ProcessConfig.is_distributed``.
        is_master: Replaces ``ProcessConfig.is_master``.
        rank: Replaces ``ProcessConfig.rank``.
        world_size: Replaces ``ProcessConfig.world_size``.
        seed_offset: Replaces ``ProcessConfig.seed_offset``.
        cuda_device_index: Replaces ``ProcessConfig.cuda_device_index``.
        backend: Replaces ``ProcessConfig.backend``.
        domain_decomposition: Replaces ``ProcessConfig.domain_decomposition``.
    """

    is_distributed: bool
    is_master: bool
    rank: int
    world_size: int
    seed_offset: int
    cuda_device_index: int | None
    backend: str | None
    domain_decomposition: DomainDecomposition | None


def make_process_config(
    *,
    device: torch.device | None = None,
    device_type: str = "cuda",
    **overrides: Unpack[ProcessConfigOverrides],
) -> ProcessConfig:
    """
    Build a process config from single-process defaults and overrides.

    Args:
        device: The device of the process. ``None`` takes ``f"{device_type}:0"``.
        device_type: The device type used when ``device`` is ``None``.
        **overrides: The :class:`ProcessConfig` fields to replace.

    Returns:
        The single-process config with the overrides applied.
    """
    base = single_process_config(device=device, device_type=device_type)
    if not overrides:
        return base
    return replace(base, **overrides)


def _resolve_slurm_job_nodelist_first_host(node_list: str) -> str:
    """
    Pick one routable hostname from ``SLURM_JOB_NODELIST`` for ``MASTER_ADDR``.

    Slurm often uses compact forms such as ``frontier[06774-06775]``. An older merge of
    the prefix with the text up to the first comma produced invalid names like
    ``frontier06774-06775``. Those names have no DNS record, so the ``env://``
    rendezvous timed out after many minutes.

    Returns:
        The first host name.

    Raises:
        RuntimeError: If the node list is empty.
    """
    raw = (node_list or "").strip()
    if not raw:
        raise RuntimeError("SLURM_JOB_NODELIST is empty.")

    try:
        proc = subprocess.run(
            ["scontrol", "show", "hostnames", raw],
            capture_output=True,
            text=True,
            check=False,
            timeout=60,
        )
        if proc.returncode == 0 and proc.stdout:
            first = proc.stdout.strip().splitlines()[0].strip()
            if first:
                return first
    except (FileNotFoundError, TimeoutError, OSError):
        pass

    m = re.match(r"^(.+)\[(\d+)-(\d+)\]$", raw)
    if m:
        return f"{m.group(1)}{m.group(2)}"

    if "[" in raw and "]" in raw:
        prefix, rest = raw.split("[", 1)
        inner = rest.split("]", 1)[0]
        if "," in inner:
            first = inner.split(",", 1)[0].strip()
            if "-" in first:
                lo = first.split("-", 1)[0].strip()
                return f"{prefix}{lo}"
            return f"{prefix}{first}"
        return f"{prefix}{inner.strip()}"

    return raw.split(",", 1)[0].strip()


def _setup_slurm_dist_env() -> None:
    if not os.environ.get("MASTER_ADDR"):
        node_list = os.environ["SLURM_JOB_NODELIST"]
        os.environ["MASTER_ADDR"] = _resolve_slurm_job_nodelist_first_host(node_list)
    os.environ["RANK"] = os.environ["SLURM_PROCID"]
    os.environ["WORLD_RANK"] = os.environ["SLURM_PROCID"]
    os.environ["LOCAL_RANK"] = os.environ["SLURM_LOCALID"]
    os.environ["WORLD_SIZE"] = os.environ["SLURM_NTASKS"]
    os.environ.setdefault("MASTER_PORT", "29500")


def _launcher_env_is_multi_process() -> bool:
    """
    Tell whether ``torchrun`` or a compatible launcher set a multi-rank job.

    The check lets a run that forgets ``--is_distributed`` still take the rank and
    master semantics when the environment already describes a multi-GPU run.

    Returns:
        True when ``RANK`` is set and ``WORLD_SIZE`` exceeds 1.
    """
    rank_s = os.environ.get("RANK")
    world_s = os.environ.get("WORLD_SIZE")
    if rank_s is None or world_s is None:
        return False
    try:
        return int(world_s) > 1
    except ValueError:
        return False


def get_machine() -> str | None:
    """
    Read the machine name from the ``MACHINE`` environment variable.

    The script ``scripts/dependencies/<machine>/export_env.sh`` sets the variable.

    Returns:
        The name in lower case. ``None`` when the variable is unset or empty.
    """
    machine = os.environ.get("MACHINE", "").strip().lower()
    return machine or None


def resolve_cuda_device_index(local_rank: int) -> int:
    """
    Map ``LOCAL_RANK`` to the CUDA index that this rank uses.

    ``ProcessConfig.cuda_device_index`` is the single source of truth for
    ``torch.cuda.set_device``, ``dist.init_process_group(device_id=...)`` and
    ``DistributedDataParallel(device_ids=...)``. Do not pass ``local_rank`` to DDP.

    The ``MACHINE`` variable selects the rule.

    - **frontier**: Slurm ``gpu-bind=single:1`` exposes one GPU per task as ``cuda:0``,
      whatever ``SLURM_LOCALID`` is.
    - **default**: ``local_rank % torch.cuda.device_count()``. It serves Perlmutter
      ``gpu-bind=none`` and ``torchrun``.

    Args:
        local_rank: The rank within the node.

    Returns:
        The CUDA device index.

    Raises:
        RuntimeError: If no CUDA device is visible.
    """
    visible_cuda = torch.cuda.device_count()
    if visible_cuda <= 0:
        raise RuntimeError(
            "Distributed CUDA run requested but no visible CUDA devices found. "
            "Run on a node with a GPU, or set `launch.device=cpu`."
        )
    if get_machine() == "frontier":
        return 0
    return local_rank % visible_cuda


def single_process_config(
    *,
    device: str | torch.device | None = None,
    device_type: str = "cuda",
) -> ProcessConfig:
    """
    Build the process config of a single, non-distributed process.

    The function ``init_process`` uses it. The solver uses it as the fallback when
    compose supplies no process config.

    Args:
        device: The device of the process. ``None`` takes ``f"{device_type}:0"``.
        device_type: The device type used when ``device`` is ``None``.

    Returns:
        A config for rank 0 of a world of one.
    """
    return ProcessConfig(
        is_distributed=False,
        is_master=True,
        rank=0,
        world_size=1,
        seed_offset=0,
        device=get_device(device if device is not None else f"{device_type}:0"),
    )


def init_process(
    is_distributed: bool = True,
    backend: str = "auto",
    device_type: str = "cuda",
    master_addr: str | None = None,
    master_port: str | None = None,
    is_slurm: bool = False,
) -> ProcessConfig:
    """
    Build the config of this process and start its process group.

    With ``is_slurm``, the function first copies the Slurm variables into the
    ``torchrun`` variables. The run is distributed when ``is_distributed`` is true or
    the launcher environment describes more than one rank, and ``RANK`` is set.
    Otherwise the function returns the single-process config. It then attaches the rank
    filter to the process logger.

    Args:
        is_distributed: Whether to start a distributed run.
        backend: The process-group backend, ``nccl``, ``mpi`` or ``gloo``. The case is
            ignored. ``auto`` takes ``nccl`` when ``device_type`` is ``cuda`` and
            ``gloo`` for any other device.
        device_type: The device type of the run.
        master_addr: The address of the rendezvous host. Give it with ``master_port`` or
            not at all. A pair of values sets ``MASTER_ADDR`` and ``MASTER_PORT``.
        master_port: The port of the rendezvous host.
        is_slurm: Whether Slurm launched the run.

    Returns:
        The config of this process.

    Raises:
        RuntimeError: If a distributed run starts and ``torch.distributed`` is not
            available. Also if ``device_type`` is ``cuda`` and no CUDA device is
            visible.
        ValueError: If a distributed run starts and ``backend`` is none of the four
            names or is not built into this torch. Also if only one of
            ``master_addr`` and ``master_port`` is given.
    """
    backend = backend.lower()
    if backend == "auto":
        backend = "nccl" if device_type == "cuda" else "gloo"
    if is_slurm:
        _setup_slurm_dist_env()

    use_distributed = is_distributed or _launcher_env_is_multi_process()

    if not use_distributed or int(os.environ.get("RANK", -1)) == -1:
        config = single_process_config(device_type=device_type)
    else:
        if not dist.is_available():
            raise RuntimeError("Requires distributed package to be available")
        available = {
            "nccl": dist.is_nccl_available,
            "mpi": dist.is_mpi_available,
            "gloo": dist.is_gloo_available,
        }
        if backend not in available:
            raise ValueError(
                f"backend must be 'auto', 'nccl', 'mpi' or 'gloo'; got {backend!r}"
            )
        if not available[backend]():
            raise ValueError(
                f"backend {backend!r} is not available in this build of torch. "
                "Choose another with `backend=`."
            )

        local_rank = int(os.environ["LOCAL_RANK"])
        rank = int(os.environ["RANK"])
        world_size = int(os.environ["WORLD_SIZE"])
        if device_type == "cuda":
            cuda_device_index = resolve_cuda_device_index(local_rank)
            device = torch.device("cuda", cuda_device_index)
        else:
            cuda_device_index = None
            device = get_device(f"{device_type}:0")
        config = ProcessConfig(
            is_distributed=True,
            rank=rank,
            world_size=world_size,
            backend=backend,
            cuda_device_index=cuda_device_index,
            device=device,
            is_master=rank == 0,
            seed_offset=rank,
        )

        if (master_addr is None) != (master_port is None):
            raise ValueError(
                "master_addr and master_port go together: give both or neither, "
                f"got master_addr={master_addr!r} and master_port={master_port!r}"
            )
        if master_addr is not None and master_port is not None:
            os.environ["MASTER_ADDR"] = master_addr
            os.environ["MASTER_PORT"] = master_port

        if not dist.is_initialized():
            dist.init_process_group(
                backend=backend,
                rank=config.rank,
                world_size=config.world_size,
                device_id=config.device if config.device.type == "cuda" else None,
                init_method="env://",
            )

        if config.device.type == "cuda":
            torch.cuda.set_device(config.device)

    from neurde.logging import NeurdeProcessLog

    NeurdeProcessLog.attach_rank_filter(config)
    return config


def end_process() -> None:
    """Destroy the default process group, if one exists."""
    if process_group_ready():
        dist.destroy_process_group()

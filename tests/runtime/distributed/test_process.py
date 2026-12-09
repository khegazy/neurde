# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
`neurde/runtime/distributed/process.py`: which CUDA device a rank binds to.

The rule is a function of the rank's local index, the ``MACHINE`` environment variable
and the number of devices the runtime shows. Both of the latter are the environment's: the
variable is set through ``monkeypatch.setenv`` and the device count through the blessed
fake (`tests.support.externals.cuda_visible_devices`).
"""

from __future__ import annotations

import pytest
import torch
import torch.distributed as dist
from neurde.runtime.distributed.process import (
    end_process,
    get_machine,
    init_process,
    resolve_cuda_device_index,
)
from tests.support.externals import cuda_visible_devices, one_rank_launcher


@pytest.mark.parametrize(
    ("local_rank", "device"),
    [
        pytest.param(0, 0, id="first_rank_first_device"),
        pytest.param(3, 3, id="last_device"),
        pytest.param(5, 1, id="ranks_beyond_the_devices_wrap_around"),
    ],
)
def test_a_local_rank_maps_onto_the_visible_devices_modulo_their_count(
    monkeypatch: pytest.MonkeyPatch, local_rank: int, device: int
) -> None:
    monkeypatch.delenv("MACHINE", raising=False)
    cuda_visible_devices(monkeypatch, 4)

    assert resolve_cuda_device_index(local_rank) == device


@pytest.mark.parametrize("local_rank", [0, 7])
def test_frontier_binds_every_rank_to_cuda_zero(
    monkeypatch: pytest.MonkeyPatch, local_rank: int
) -> None:
    """Slurm's ``gpu-bind=single:1`` exposes one GPU per task as ``cuda:0``."""
    monkeypatch.setenv("MACHINE", "frontier")
    cuda_visible_devices(monkeypatch, 1)

    assert resolve_cuda_device_index(local_rank) == 0


def test_a_cuda_run_with_no_visible_device_is_refused(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("MACHINE", raising=False)
    cuda_visible_devices(monkeypatch, 0)

    with pytest.raises(RuntimeError, match="no visible CUDA"):
        resolve_cuda_device_index(0)


@pytest.mark.parametrize(
    ("value", "machine"),
    [
        pytest.param("Frontier", "frontier", id="lower_cased"),
        pytest.param("", None, id="empty_is_no_machine"),
    ],
)
def test_the_machine_is_read_from_the_environment(
    monkeypatch: pytest.MonkeyPatch, value: str, machine: str | None
) -> None:
    monkeypatch.setenv("MACHINE", value)

    assert get_machine() == machine


def test_an_unknown_backend_is_a_value_error(monkeypatch: pytest.MonkeyPatch) -> None:
    one_rank_launcher(monkeypatch)

    with pytest.raises(ValueError, match="backend must be"):
        init_process(backend="carrier-pigeon", device_type="cpu")

    assert not dist.is_initialized()


def test_a_cpu_run_starts_its_group_without_binding_a_cuda_device(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    one_rank_launcher(monkeypatch)

    try:
        config = init_process(backend="gloo", device_type="cpu")

        assert config.is_distributed
        assert config.device.type == "cpu"
        assert config.cuda_device_index is None
        assert dist.is_initialized()
    finally:
        end_process()


@pytest.mark.parametrize(
    ("device_type", "backend"),
    [
        pytest.param("cpu", "gloo", id="cpu"),
        pytest.param("cuda", "nccl", id="cuda"),
    ],
)
def test_the_automatic_backend_follows_the_device_of_the_run(
    monkeypatch: pytest.MonkeyPatch, device_type: str, backend: str
) -> None:
    one_rank_launcher(monkeypatch)
    cuda_visible_devices(monkeypatch, 1)
    monkeypatch.setattr(dist, "is_nccl_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "set_device", lambda device: None)
    started: list[str] = []
    monkeypatch.setattr(
        dist, "init_process_group", lambda **kwargs: started.append(kwargs["backend"])
    )

    config = init_process(device_type=device_type)

    assert (config.backend, started) == (backend, [backend])


def test_a_backend_that_the_run_names_replaces_the_automatic_one(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    one_rank_launcher(monkeypatch)
    try:
        config = init_process(backend="gloo", device_type="cpu")

        assert (config.backend, dist.get_backend()) == ("gloo", "gloo")
    finally:
        end_process()


def test_a_distributed_cuda_run_with_no_visible_device_is_refused_before_the_group(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    one_rank_launcher(monkeypatch)
    monkeypatch.delenv("MACHINE", raising=False)
    cuda_visible_devices(monkeypatch, 0)

    with pytest.raises(RuntimeError, match="no visible CUDA"):
        init_process(backend="gloo", device_type="cuda")

    assert not dist.is_initialized()


def test_a_backend_that_torch_was_built_without_is_a_value_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The refusal is an exception that ``python -O`` keeps, as an ``assert`` is not."""
    one_rank_launcher(monkeypatch)
    monkeypatch.setattr(dist, "is_gloo_available", lambda: False)

    with pytest.raises(ValueError, match="'gloo' is not available"):
        init_process(backend="gloo", device_type="cpu")

    assert not dist.is_initialized()


@pytest.mark.parametrize(
    ("master_addr", "master_port"),
    [
        pytest.param("127.0.0.1", None, id="address_only"),
        pytest.param(None, "29500", id="port_only"),
    ],
)
def test_a_rendezvous_address_without_its_port_is_a_value_error(
    monkeypatch: pytest.MonkeyPatch, master_addr: str | None, master_port: str | None
) -> None:
    one_rank_launcher(monkeypatch)

    with pytest.raises(ValueError, match="master_addr and master_port"):
        init_process(
            backend="gloo",
            device_type="cpu",
            master_addr=master_addr,
            master_port=master_port,
        )

    assert not dist.is_initialized()

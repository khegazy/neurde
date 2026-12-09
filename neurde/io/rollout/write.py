# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The entry points that write a rollout file with the backend of its path.

The files are grouped, paired or flat. The functions pick the backend from the path
suffix or the config. They load its writer class on demand and call it. The backend
modules are not imported at the top, so ADIOS2 stays optional until it is selected. The
backends are the registrations of ``register_rollout_backend``
(:mod:`neurde.config.common.rollout_backends`).

`neurde.io`, `neurde.io.rollout`, the diagnostics, the evaluation code and the synthetic
export import these functions. The backends do not import this file. A caller writes a
file without importing a backend.
"""

from __future__ import annotations

import importlib
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

import numpy as np

from neurde.config.common.discretization import DiscretizationConfig
from neurde.config.common.rollout_backends import (
    ROLLOUT_BACKEND_REGISTRY,
    ClassLoader,
    PersistentRolloutBackend,
    RolloutBackendOrAuto,
    rollout_backend_registration,
)
from neurde.config.components.io import IOConfig
from neurde.io.rollout.backends.protocol import (
    GroupedRolloutWriter,
    PairedForecastWriter,
)
from neurde.runtime.distributed.layout import DomainDecomposition
from neurde.runtime.distributed.process import single_process_config


def infer_rollout_write_backend(path: Path) -> PersistentRolloutBackend:
    """
    Infer the write backend from the suffix of a path.

    Args:
        path: The output path.

    Returns:
        The backend whose suffixes include the suffix of *path*.

    Raises:
        ValueError: If no backend uses the suffix.
    """
    suffix = path.suffix.lower()
    for backend, registration in ROLLOUT_BACKEND_REGISTRY.items():
        if suffix in registration.suffixes:
            return backend
    raise ValueError(
        f"Cannot infer rollout write backend from suffix {suffix!r}; "
        f"pass backend= one of {sorted(ROLLOUT_BACKEND_REGISTRY)} explicitly."
    )


def resolve_rollout_write_backend(
    path: Path,
    backend: RolloutBackendOrAuto = "auto",
) -> PersistentRolloutBackend:
    """
    Resolve the write backend for a path and check that the suffix matches it.

    Args:
        path: The output path.
        backend: A backend, or ``auto`` to infer it from the suffix.

    Returns:
        The backend.

    Raises:
        ValueError: If the suffix does not match the backend.
    """
    if backend == "auto":
        return infer_rollout_write_backend(path)
    suffix = path.suffix.lower()
    allowed = rollout_backend_registration(backend).suffixes
    if suffix not in allowed:
        raise ValueError(
            f"backend={backend!r} requires suffix "
            f"{', '.join(sorted(allowed))}; got {suffix!r} on {path}"
        )
    return backend


def forecast_output_filename(start_idx: int, backend: PersistentRolloutBackend) -> str:
    """
    Return the basename of a forecast eval artifact for an IO backend.

    Args:
        start_idx: The start index of the forecast.
        backend: The IO backend. It sets the suffix.

    Returns:
        The basename, ``forecast_t0-<start_idx>`` and the suffix.
    """
    suffix = rollout_backend_registration(backend).suffixes[0]
    return f"forecast_t0-{start_idx}{suffix}"


def eval_output_filename(stem: str, backend: PersistentRolloutBackend) -> str:
    """
    Return the basename of a non-forecast eval artifact, such as metrics or snapshots.

    Args:
        stem: The name without a suffix.
        backend: The IO backend. It sets the suffix.

    Returns:
        The basename.
    """
    suffix = rollout_backend_registration(backend).suffixes[0]
    return f"{stem}{suffix}"


def resolve_configured_rollout_backend(
    io: IOConfig,
    *,
    hint_path: Path | None = None,
) -> PersistentRolloutBackend:
    """
    Resolve ``io.backend`` to a concrete rollout writer backend.

    ``auto`` infers the backend from *hint_path* when it is given. Otherwise it gives
    HDF5.

    Args:
        io: The IO config.
        hint_path: The output path that ``auto`` infers from.

    Returns:
        The backend.
    """
    backend = io.backend
    if backend != "auto":
        return backend
    if hint_path is not None:
        return infer_rollout_write_backend(hint_path)
    return "hdf5"


def write_flat_array_file(
    output_path: Path,
    arrays: Mapping[str, np.ndarray],
    *,
    backend: RolloutBackendOrAuto = "auto",
    io_config: IOConfig | None = None,
    layout_profile: str = "flat",
) -> Path:
    """
    Write path-keyed numpy arrays, for eval metrics and pointwise snapshots.

    HDF5 stores nested groups through ``/`` paths. ADIOS2 writes one BP step.

    Args:
        output_path: The file to write.
        arrays: The arrays by disk path.
        backend: The backend, or ``auto`` to infer it from the suffix.
        io_config: The IO config for ADIOS2. `None` uses the default BP config.
        layout_profile: The value of the layout profile attribute.

    Returns:
        *output_path*.

    Raises:
        ValueError: If the backend is neither ``hdf5`` nor ``adios2``, the two that
            write flat files.
    """
    from neurde.io.rollout.attrs import LAYOUT_PROFILE_ATTR

    resolved_backend = resolve_rollout_write_backend(output_path, backend)
    payload = {key: np.asarray(value) for key, value in arrays.items()}
    if resolved_backend == "hdf5":
        import h5py

        output_path.parent.mkdir(parents=True, exist_ok=True)
        with h5py.File(output_path, "w") as handle:
            handle.attrs[LAYOUT_PROFILE_ATTR] = layout_profile
            for key, data in payload.items():
                handle.create_dataset(key, data=data)
        return output_path
    if resolved_backend != "adios2":
        raise ValueError(
            f"rollout backend {resolved_backend!r} has no flat array writer: only "
            "hdf5 and adios2 write the eval metrics and snapshots"
        )

    from neurde.io.rollout.backends.adios2.paired import remove_bp_path
    from neurde.io.rollout.backends.adios2.writer import (
        DEFAULT_BP_IO_CONFIG,
        Adios2StepWriter,
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    remove_bp_path(output_path)
    writer = Adios2StepWriter(
        str(output_path),
        process_config=single_process_config(device_type="cpu"),
        domain_decomposition=DomainDecomposition.disabled(),
        io_config=io_config or DEFAULT_BP_IO_CONFIG,
        extra_attributes={LAYOUT_PROFILE_ATTR: layout_profile},
    )
    try:
        writer.write_step(payload)
    finally:
        writer.close()
    return output_path


# The writer class is named by its registration and imported lazily, so its type is
# known to the caller (grouped or paired), not here.
def _load_writer(loader: ClassLoader, *, io_config: IOConfig | None) -> Any:  # noqa: ANN401
    module_name, class_name = loader
    module = importlib.import_module(module_name)
    return getattr(module, class_name)(io_config=io_config)


def get_grouped_rollout_writer(
    backend: PersistentRolloutBackend,
    *,
    io_config: IOConfig | None = None,
) -> GroupedRolloutWriter:
    """
    Return the bulk grouped writer of a backend, loaded on demand.

    Args:
        backend: The backend.
        io_config: The IO config that the writer takes.

    Returns:
        The writer.
    """
    registration = rollout_backend_registration(backend)
    return _load_writer(registration.grouped_writer, io_config=io_config)


def get_paired_forecast_writer(
    backend: PersistentRolloutBackend,
    *,
    io_config: IOConfig | None = None,
) -> PairedForecastWriter:
    """
    Return the paired forecast writer of a backend, loaded on demand.

    Args:
        backend: The backend.
        io_config: The IO config that the writer takes.

    Returns:
        The writer.
    """
    registration = rollout_backend_registration(backend)
    return _load_writer(registration.paired_writer, io_config=io_config)


def write_grouped_rollout_file(
    output_path: Path,
    *,
    backend: PersistentRolloutBackend,
    discretization: DiscretizationConfig,
    observables: dict[str, np.ndarray],
    dists: dict[str, np.ndarray],
    time: np.ndarray | None = None,
    time_convection: np.ndarray | None = None,
    time_index: np.ndarray | None = None,
    io_config: IOConfig | None = None,
) -> Path:
    """
    Write the grouped rollout datasets that ``NeurdeDataset`` reads.

    *backend* selects the IO implementation. The suffix of *output_path* must match it:
    ``.h5`` or ``.hdf5`` for HDF5 and ``.bp`` for ADIOS2.

    Args:
        output_path: The file to write.
        backend: The IO backend.
        discretization: The discretization of the run.
        observables: The observables by name, in the grouped layout
            ``(B, C, T, *spatial)``.
        dists: The populations by name, in the grouped layout.
        time: The PHYSICAL elapsed time at each step.
        time_convection: The dimensionless convective time at each step. Leave it out
            when the producer has no convection reference.
        time_index: The step index of each slot.
        io_config: The IO config that the writer takes.

    Returns:
        The path that the writer wrote.
    """
    resolved = resolve_rollout_write_backend(output_path, backend)
    writer = get_grouped_rollout_writer(resolved, io_config=io_config)
    return writer.write_grouped_rollout(
        output_path,
        discretization=discretization,
        observables=observables,
        dists=dists,
        time=time,
        time_convection=time_convection,
        time_index=time_index,
    )


def write_paired_forecast_file(
    output_path: Path,
    *,
    arrays: Mapping[str, np.ndarray],
    backend: RolloutBackendOrAuto = "auto",
    discretization: DiscretizationConfig | None = None,
    diagnostics: Mapping[str, Mapping[str, np.ndarray]] | None = None,
    all_record_steps: Iterable[int] | None = None,
    rollout_attrs: Mapping[str, str] | None = None,
    io_config: IOConfig | None = None,
) -> Path:
    """
    Write a paired (eval-forecast) rollout file.

    *rollout_attrs* records how the rollout that produced this forecast ended, so a file
    with fewer horizons than were asked for says why.

    *arrays* maps full disk paths to numpy arrays. When *diagnostics* is given, the
    write embeds it under ``diagnostics/`` in the same session. That is better than a
    later call of :func:`write_forecast_diagnostics`, especially for ADIOS2, where an
    update after the write rewrites the BP file.

    *backend* is ``auto``, which uses the suffix, or an explicit ``hdf5`` or ``adios2``.
    The suffix of the path must match it.

    Args:
        output_path: The file to write.
        arrays: The arrays by full disk path.
        backend: The backend, or ``auto``.
        discretization: The discretization of the run. `None` writes none.
        diagnostics: The ``pred`` and ``target`` series of each diagnostic, by name.
        all_record_steps: The recorded steps of the diagnostics.
        rollout_attrs: How the rollout ended, as attributes.
        io_config: The IO config that the writer takes.

    Returns:
        The path that the writer wrote.
    """
    resolved = resolve_rollout_write_backend(output_path, backend)
    writer = get_paired_forecast_writer(resolved, io_config=io_config)
    return writer.write_paired_forecast(
        output_path,
        arrays=arrays,
        discretization=discretization,
        diagnostics=diagnostics,
        all_record_steps=all_record_steps,
        rollout_attrs=rollout_attrs,
    )


def write_forecast_diagnostics(
    output_path: Path,
    *,
    diagnostics: Mapping[str, Mapping[str, np.ndarray]],
    all_record_steps: Iterable[int],
    backend: RolloutBackendOrAuto = "auto",
    io_config: IOConfig | None = None,
) -> Path:
    """
    Embed forecast scalar diagnostics into an existing paired forecast file.

    The layout is the same for both backends::

        diagnostics/steps
        diagnostics/<name>/pred
        diagnostics/<name>/target

    The backends differ:

    * HDF5 opens the file in append mode and replaces any earlier ``diagnostics/``
      group.
    * ADIOS2 cannot append to a BP file with this layout. It reloads the field arrays
      and rewrites the file with the diagnostics included. Embed the diagnostics at the
      first write with :func:`write_paired_forecast_file` when you can.

    Args:
        output_path: The existing paired forecast file.
        diagnostics: The ``pred`` and ``target`` series of each diagnostic, by name.
        all_record_steps: The recorded steps.
        backend: The backend, or ``auto`` to infer it from the suffix.
        io_config: The IO config that the writer takes.

    Returns:
        The path that the writer wrote.
    """
    resolved = resolve_rollout_write_backend(output_path, backend)
    writer = get_paired_forecast_writer(resolved, io_config=io_config)
    return writer.write_forecast_diagnostics(
        output_path,
        diagnostics=diagnostics,
        all_record_steps=all_record_steps,
    )

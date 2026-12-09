# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Define the rollout backends: their names, their file suffixes and how to load them.

``ROLLOUT_BACKEND_REGISTRY`` holds each backend by the name that ``io.backend`` uses.
``register_rollout_backend`` fills it. A package adds a backend with it, and a config
that names the backend then validates. The built-in backends are ``hdf5`` and
``adios2``. ``auto`` is no backend: the caller resolves it from a path.
``persistent_rollout_backend_search_order`` gives the order in which a reader tries the
two backends that Neurde reads, and ``require_readable_rollout_backend`` refuses the
others by name.

A backend is registered with the module and the class name of each of its classes, as
strings. The module is imported on first use, so ADIOS2 stays optional until a run
selects it. The ``IOConfig`` block and the code in :mod:`neurde.io` share the registry
through this file. It does not import :mod:`neurde.io`, which would close an import cycle
through :mod:`neurde.io.gather.recorder`.
"""

from __future__ import annotations

from dataclasses import dataclass

from neurde.config.plugins import load_external_plugins

type PersistentRolloutBackend = str
"""The name of a registered rollout backend: ``hdf5``, ``adios2`` or a plugin's."""

type RolloutBackendOrAuto = str
"""A registered backend name, or ``auto``."""

type RolloutBackend = str
"""The value of ``io.backend``: a registered backend name, or ``auto``."""

type ClassLoader = tuple[str, str]
"""The module and the class name of a class that is imported on first use."""

PERSISTENT_ROLLOUT_BACKEND_ORDER: tuple[
    PersistentRolloutBackend, PersistentRolloutBackend
] = ("hdf5", "adios2")


@dataclass(frozen=True, slots=True)
class RolloutBackendRegistration:
    """
    What a rollout backend name stands for: its file suffixes and the classes it loads.

    ``register_rollout_backend`` makes one for each name.
    """

    # The suffixes of the files of the backend, in lower case, each with its dot. The
    # first one names a file that Neurde creates.
    suffixes: tuple[str, ...]
    # The class that writes a finished grouped rollout in one call. It meets
    # `GroupedRolloutWriter` and takes `io_config` in its constructor.
    grouped_writer: ClassLoader
    # The class that writes a paired forecast in one call. It meets
    # `PairedForecastWriter` and takes `io_config` in its constructor.
    paired_writer: ClassLoader
    # The `RecordingBackend` subclass that records a rollout while it runs.
    recording: ClassLoader


ROLLOUT_BACKEND_REGISTRY: dict[
    PersistentRolloutBackend, RolloutBackendRegistration
] = {}
"""The rollout backends by the name that ``io.backend`` uses."""


def register_rollout_backend(
    name: PersistentRolloutBackend,
    *,
    suffixes: tuple[str, ...],
    grouped_writer: ClassLoader,
    paired_writer: ClassLoader,
    recording: ClassLoader,
) -> None:
    """
    Register a rollout backend under a name.

    The classes are named, not given, so that the module of a backend is imported only
    when a run selects it. A second registration of the same backend is accepted.

    Args:
        name: The value of ``io.backend`` that selects the backend, in lower case.
        suffixes: The suffixes of the files of the backend, each with its dot and in
            lower case. The first one names the files that Neurde creates.
        grouped_writer: The module and the class of the grouped writer
            (:class:`~neurde.io.rollout.backends.protocol.GroupedRolloutWriter`).
        paired_writer: The module and the class of the paired forecast writer
            (:class:`~neurde.io.rollout.backends.protocol.PairedForecastWriter`).
        recording: The module and the class of the recording backend
            (:class:`~neurde.io.rollout.backends.recording.RecordingBackend`).

    Raises:
        ValueError: If no suffix is given, or one does not start with a dot or is not
            in lower case. Also if the name belongs to another registration, or another
            backend uses a suffix.
    """
    registration = RolloutBackendRegistration(
        suffixes=suffixes,
        grouped_writer=grouped_writer,
        paired_writer=paired_writer,
        recording=recording,
    )
    if not suffixes or any(
        not suffix.startswith(".") or suffix != suffix.lower() for suffix in suffixes
    ):
        raise ValueError(
            f"rollout backend {name!r} needs file suffixes, each in lower case with "
            f"its dot (such as '.h5'); got {suffixes!r}"
        )
    existing = ROLLOUT_BACKEND_REGISTRY.get(name)
    if existing is not None and existing != registration:
        raise ValueError(
            f"rollout backend {name!r} is already registered with {existing}; cannot "
            f"register {registration}."
        )
    for other, held in ROLLOUT_BACKEND_REGISTRY.items():
        clash = set(held.suffixes) & set(suffixes)
        if other != name and clash:
            raise ValueError(
                f"rollout backend {name!r} cannot use the suffix {sorted(clash)}: "
                f"the backend {other!r} uses it"
            )
    ROLLOUT_BACKEND_REGISTRY[name] = registration


def rollout_backend_registration(
    name: PersistentRolloutBackend,
) -> RolloutBackendRegistration:
    """
    Return the registration of a rollout backend.

    A name that is not registered is looked for among the plugins before it is refused.

    Args:
        name: The backend name, as ``io.backend`` spells it. ``auto`` is no backend.

    Returns:
        The suffixes and the class loaders of the backend.

    Raises:
        ValueError: If no backend is registered under the name. The message lists the
            registered names.
    """
    if name not in ROLLOUT_BACKEND_REGISTRY:
        load_external_plugins()
    registration = ROLLOUT_BACKEND_REGISTRY.get(name)
    if registration is None:
        raise ValueError(
            f"unknown rollout backend {name!r}; the registered ones are "
            f"{sorted(ROLLOUT_BACKEND_REGISTRY)} (or 'auto' where a path can tell). A "
            "new one registers with register_rollout_backend (see "
            "neurde/config/common/rollout_backends.py)"
        )
    return registration


def persistent_rollout_backend_search_order(
    preferred: PersistentRolloutBackend | None,
) -> tuple[PersistentRolloutBackend, PersistentRolloutBackend]:
    """
    Order the persistent backends that a reader tries.

    Args:
        preferred: The backend that the caller prefers, or ``None`` for the default
            order.

    Returns:
        ``("adios2", "hdf5")`` when ``preferred`` is ``"adios2"``. Otherwise the default
        order, ``("hdf5", "adios2")``.
    """
    if preferred == "adios2":
        return ("adios2", "hdf5")
    return PERSISTENT_ROLLOUT_BACKEND_ORDER


def require_readable_rollout_backend(
    name: PersistentRolloutBackend,
) -> PersistentRolloutBackend:
    """
    Refuse a backend whose files the Neurde readers cannot read.

    The readers of Neurde cover ``hdf5`` and ``adios2``. A registration holds writers
    and no reader, so a plugin backend writes files that its own package reads.

    Args:
        name: The backend name, with ``auto`` already resolved.

    Returns:
        *name*, when it is one of the two backends that Neurde reads.

    Raises:
        ValueError: If no backend is registered under the name, or the backend is a
            plugin's. The message names the backend and the two that Neurde reads.
    """
    if name in PERSISTENT_ROLLOUT_BACKEND_ORDER:
        return name
    rollout_backend_registration(name)
    raise ValueError(
        f"cannot read the rollout backend {name!r}: Neurde reads "
        f"{' and '.join(PERSISTENT_ROLLOUT_BACKEND_ORDER)} files only. A backend "
        "that a plugin registers writes files that the package of the plugin reads."
    )


register_rollout_backend(
    "hdf5",
    suffixes=(".h5", ".hdf5", ".vtkhdf"),
    grouped_writer=(
        "neurde.io.rollout.backends.hdf5.grouped",
        "Hdf5GroupedRolloutWriter",
    ),
    paired_writer=(
        "neurde.io.rollout.backends.hdf5.paired",
        "Hdf5PairedForecastWriter",
    ),
    recording=("neurde.io.rollout.backends.hdf5.writer", "Hdf5Recording"),
)
register_rollout_backend(
    "adios2",
    suffixes=(".bp",),
    grouped_writer=(
        "neurde.io.rollout.backends.adios2.grouped",
        "Adios2GroupedRolloutWriter",
    ),
    paired_writer=(
        "neurde.io.rollout.backends.adios2.paired",
        "Adios2PairedForecastWriter",
    ),
    recording=("neurde.io.rollout.backends.adios2.recording", "Adios2Recording"),
)


__all__ = [
    "PERSISTENT_ROLLOUT_BACKEND_ORDER",
    "ROLLOUT_BACKEND_REGISTRY",
    "PersistentRolloutBackend",
    "RolloutBackend",
    "RolloutBackendOrAuto",
    "RolloutBackendRegistration",
    "persistent_rollout_backend_search_order",
    "register_rollout_backend",
    "require_readable_rollout_backend",
    "rollout_backend_registration",
]

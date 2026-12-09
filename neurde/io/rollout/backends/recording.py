# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The storage half of a :class:`~neurde.io.gather.recorder.ResultRecorder`.

A recorder decides *what* one rollout records: the policy, the units, the time-axis
bookkeeping and the in-memory forecast tape. A :class:`RecordingBackend` decides *how it
reaches disk*. It owns the open file or stream and answers every question the recorder
asks of it, so the recorder never branches on the backend's name.

The recorder and both backends import this contract, and the backends import the
recorder for typing only. To add a backend ``<name>``, subclass
:class:`RecordingBackend` and register it, with its writers, through
``register_rollout_backend`` (:mod:`neurde.config.common.rollout_backends`).
:func:`recording_backend` loads it by name. The bulk writers of finished rollouts are a
separate contract (:mod:`neurde.io.rollout.backends.protocol`).
"""

from __future__ import annotations

import importlib
from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar

import torch

from neurde.config.common.discretization import DiscretizationConfig
from neurde.config.common.rollout_backends import (
    PersistentRolloutBackend,
    rollout_backend_registration,
)
from neurde.fields.recording import RecordingPayload

if TYPE_CHECKING:
    from neurde.io.gather.recorder import ResultRecorder
    from neurde.io.rollout.geometry_metadata import RecordingGeometry


class RecordingBackend(ABC):
    """
    One storage backend's half of a recorder's rollout recording.

    Args:
        recorder: The recorder that owns the backend and the rollout it records.

    Attributes:
        name: The backend's name, as ``io.backend`` spells it.
        suffix: The file suffix of the output.
        resizes_time_axis: Whether the file's time axis is pre-sized and can be grown,
            trimmed and compacted.
        recorder: The recorder that owns the backend.
    """

    name: ClassVar[PersistentRolloutBackend]
    suffix: ClassVar[str]
    resizes_time_axis: ClassVar[bool] = False

    def __init__(self, recorder: ResultRecorder) -> None:
        self.recorder = recorder

    @property
    def per_rank_files(self) -> bool:
        """Whether a domain-decomposed run writes one file per rank."""
        return False

    @property
    @abstractmethod
    def is_open(self) -> bool:
        """Whether a file or stream is open, or a worker is still writing to one."""

    @abstractmethod
    def open(
        self,
        *,
        output_address: str,
        initial: RecordingPayload,
        attributes: Mapping[str, str | int | float],
        geometry: RecordingGeometry,
        obstacles: Sequence[Any] | None,
        pred_length: int,
        output_device: torch.device,
        save_config: dict[str, object] | None,
        save_dir: Path,
        resume_completed_sim_steps: int | None,
    ) -> None:
        """
        Open the rollout's output and write its initial state.

        ``resume_completed_sim_steps`` is ``None`` for a fresh run. It is the number of
        steps already on disk when a resumed run continues.

        Args:
            output_address: Path of the file or stream to open.
            initial: The state to write first, in the units of the case. It is the
                initial state for a fresh run and the checkpoint's state for a resumed
                one.
            attributes: What the output says about the run. The backend stamps them on
                it.
            geometry: The solid mask and the overlays that the run starts with.
            obstacles: The geometry of the obstacles of the run, or ``None`` without
                obstacles. Only mesh obstacles add provenance to the output.
            pred_length: The number of time slots of the rollout.
            output_device: The device on which the recorder prepares values before they
                are written.
            save_config: The run's configuration for the ``SIMULATION_CONFIG_FILE`` YAML
                file, or ``None`` for no such file.
            save_dir: The directory of the ``SIMULATION_CONFIG_FILE`` file.
            resume_completed_sim_steps: The number of completed steps of the run that a
                resumed run continues, or ``None`` for a fresh run.
        """

    def snapshot(self, payload: RecordingPayload) -> RecordingPayload:
        """
        Copy *payload* as the tensors that :meth:`write_step` reads.

        The copies sit on the recorder's output device. The next step of the simulation
        cannot overwrite them.

        Args:
            payload: The state to copy.

        Returns:
            The copy of *payload*.
        """
        return payload.to_device(self.recorder.output_device)

    @abstractmethod
    def write_step(
        self,
        index: int,
        payload: RecordingPayload,
        pred_length: int,
        output_device: torch.device,
    ) -> None:
        """
        Record one step's snapshot.

        A backend with a write queue enqueues the snapshot.

        Args:
            index: The step of the snapshot. The HDF5 backend writes it to time slot
                ``index - 1``. The ADIOS2 backend ignores it.
            payload: The snapshot, as :meth:`snapshot` returns it.
            pred_length: The number of time slots of the rollout.
            output_device: The device on which the recorder prepares values before they
                are written.
        """

    @abstractmethod
    def write_metadata(self, metadata: Mapping[str, object]) -> None:
        """
        Stamp file-level metadata before :meth:`close`.

        The metadata holds the summary and the finish status.

        Args:
            metadata: The attribute values by attribute name.
        """

    @abstractmethod
    def discretization(self) -> DiscretizationConfig | None:
        """
        Return the discretization that the open output carries.

        Returns:
            The discretization, or ``None`` when the output has none.
        """

    @abstractmethod
    def estimated_drain_seconds(self) -> float:
        """
        Estimate the time to flush what is queued or in flight.

        Returns:
            The time in seconds, ``0.0`` when nothing is queued.
        """

    @abstractmethod
    def close(self) -> None:
        """Flush and close the output."""

    @abstractmethod
    def abort(self, status: str) -> None:
        """
        Close an output whose rollout failed or was interrupted.

        This method never raises.

        Args:
            status: The rollout status, stamped as ``neurde_rollout_status``.
        """

    def drain(self) -> None:
        """
        Wait for the queued writes.

        This call must precede any main-thread change of the file.
        """

    def time_axis_length(self) -> int | None:
        """
        Return the physical length of the time axis.

        Returns:
            The length in slots, or ``None`` when the axis has no fixed length.
        """
        return None

    def expand_time_axis(self, new_time_length: int) -> int:
        """
        Grow the time axis to *new_time_length* slots.

        Args:
            new_time_length: The new length of the time axis, in slots.

        Returns:
            The number of datasets grown. The base class grows none.
        """
        return 0

    def trim_time_axis(self, new_time_length: int) -> int:
        """
        Shrink the time axis to *new_time_length* slots.

        Args:
            new_time_length: The new length of the time axis, in slots.

        Returns:
            The number of datasets trimmed. The base class trims none.
        """
        return 0

    def compact(self) -> None:
        """Rewrite the output so its size on disk matches its logical shapes."""

    @abstractmethod
    def record_geometry(self, slot: int, recording_geometry: RecordingGeometry) -> None:
        """
        Store that the geometry is *recording_geometry* from time slot *slot* on.

        The initial geometry is stored when the output opens. A backend calls this for
        each saved frame whose masks differ from the frame before, so an obstacle that
        moves leaves the position it had in every frame.

        Args:
            slot: The time slot of the first frame that has this geometry. The slot of
                a frame is its step less one.
            recording_geometry: The masks and overlays from that slot on.
        """

    def write_viz_sidecar(self) -> None:
        """Write the viewer files that sit beside a finished rollout."""


def recording_backend(name: PersistentRolloutBackend) -> type[RecordingBackend]:
    """
    Return the recording backend registered under *name*.

    The function imports the backend module on its first use. A name that no backend
    registered raises ``ValueError``, and the message lists the registered names.

    Args:
        name: The backend name, as ``io.backend`` spells it. ``auto`` is not a name: the
            caller resolves it first, with
            :func:`~neurde.io.rollout.write.resolve_configured_rollout_backend`.

    Returns:
        The :class:`RecordingBackend` subclass of that backend.

    Raises:
        TypeError: If the registered class is not a :class:`RecordingBackend`.
    """
    module_name, class_name = rollout_backend_registration(name).recording
    backend = getattr(importlib.import_module(module_name), class_name)
    if not (isinstance(backend, type) and issubclass(backend, RecordingBackend)):
        raise TypeError(
            f"the recording of rollout backend {name!r} ({module_name}.{class_name}) "
            "is not a RecordingBackend subclass"
        )
    return backend

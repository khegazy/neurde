# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The step writer of a BP file and its default IO settings.

The file holds ``Adios2StepWriter``, which writes the variables and attributes of each
step to a BP file through a transport, and ``DEFAULT_BP_IO_CONFIG``.

``adios2/grouped.py``, ``adios2/paired.py``, ``adios2/recording.py``,
``neurde.io.rollout.write`` and the coarse-graining ADIOS2 store import it. Transport
selection lives in ``transport.py`` and the recorder's backend in ``recording.py``, so
this file holds only what a step carries.
"""

from __future__ import annotations

import time
from collections.abc import Mapping
from typing import Any

import yaml

from neurde.config.components.io import IOConfig
from neurde.io.common.async_drain_settings import AsyncDrainRateTracker
from neurde.io.rollout.backends.adios2.transport import WriterMode, open_transport
from neurde.logging import NeurdeProcessLog
from neurde.runtime.distributed.layout import DomainDecomposition
from neurde.runtime.distributed.process import ProcessConfig

DEFAULT_BP_IO_CONFIG = IOConfig(adios2={"engine": "BP5"})
"""IO config for BP files written outside a run (eval artifacts, bulk exports)."""


class Adios2StepWriter:
    """
    A step-wise writer of a BP file.

    The writer decides which variables and attributes each step carries. How a step
    reaches the file is the business of its transport
    (:mod:`~neurde.io.rollout.backends.adios2.transport`). The transport is the Stream
    API for a fresh file. It is the low-level engine to append or to put from the GPU.

    Args:
        output_path: Path of the ``.bp`` file.
        process_config: The process configuration. Only its master rank writes
            attributes.
        domain_decomposition: The domain decomposition of the run. ``None`` means none.
        io_config: The IO settings. ``None`` selects a default ``IOConfig``.
        extra_attributes: Attributes written with the first step, by name. ``None``
            means none.
        mode: ``"write"`` creates the file and ``"append"`` adds steps to an existing
            one.
        append_after_steps: The number of existing steps to keep when ``mode`` is
            ``"append"``.
    """

    def __init__(
        self,
        output_path: str,
        process_config: ProcessConfig,
        domain_decomposition: DomainDecomposition | None,
        io_config: IOConfig | None,
        extra_attributes: dict[str, Any] | None = None,
        mode: WriterMode = "write",
        append_after_steps: int | None = None,
    ) -> None:
        self.output_path = output_path
        self.process_config = process_config
        self.domain_decomposition = (
            domain_decomposition or DomainDecomposition.disabled()
        )
        self.io_config = io_config or IOConfig()
        self.extra_attributes = extra_attributes or {}
        self._is_master = process_config.is_master
        self._drain_tracker = AsyncDrainRateTracker(self.io_config.async_drain)
        self._attributes_written = False
        self._transport = open_transport(
            output_path,
            io_config=self.io_config,
            mode=mode,
            append_after_steps=append_after_steps,
            process_config=process_config,
            domain_decomposition=self.domain_decomposition,
            log=NeurdeProcessLog(__name__, process_config),
        )

    def _write_common_attributes(self) -> None:
        if self._attributes_written:
            return
        self._attributes_written = True
        if not self._is_master:
            return
        if self.domain_decomposition.enabled:
            self._transport.write_attribute(
                "neurde/domain_decomposition",
                yaml.safe_dump(self.domain_decomposition.to_attr_dict()),
            )
        for key, value in self.extra_attributes.items():
            if value is not None:
                self._transport.write_attribute(key, value)

    def write_step(
        self,
        step_data: dict[str, Any],
        attributes: Mapping[str, Any] | None = None,
    ) -> None:
        """
        Write the variables of one step and stamp its attributes.

        A later step's attribute replaces an earlier one of the same name when a reader
        merges the attributes of the file.

        Args:
            step_data: The values by variable name. The writer puts them in sorted name
                order.
            attributes: Attributes to stamp in this step, by name. The master rank
                writes them and keeps them in ``extra_attributes``.
        """
        transport = self._transport
        transport.begin_step()
        self._write_common_attributes()
        if attributes and self._is_master:
            for key, value in attributes.items():
                transport.write_attribute(key, value)
                self.extra_attributes[key] = value
        for key in sorted(step_data):
            transport.write_value(key, step_data[key])
        # The end of the step is when the flush wall time the drain estimate uses
        # is spent.
        t0 = time.perf_counter()
        transport.end_step()
        self._drain_tracker.record(time.perf_counter() - t0)

    def estimated_drain_seconds(self) -> float:
        """
        Estimate the in-flight BP5 flush time, one step, from recent EndStep timings.

        SLURM walltime preemption uses it when ``io.async_drain.walltime_preempt`` is
        enabled. With ``AsyncWrite``, EndStep can return before the disk I/O completes.
        The tracker uses robust recent finalize times as a conservative budget.

        Returns:
            The estimate in seconds.
        """
        return self._drain_tracker.estimated_drain_seconds(1)

    def write_metadata(self, metadata: Mapping[str, Any]) -> None:
        """
        Write or overwrite the file metadata at finalize time.

        Only the master rank writes. A value of ``None`` is skipped.

        Args:
            metadata: The attribute values by attribute name.
        """
        if not self._is_master or not metadata:
            return
        self._transport.begin_step()
        for key, value in metadata.items():
            if value is None:
                continue
            self._transport.write_attribute(key, value)
            self.extra_attributes[key] = value
        self._transport.end_step()

    def close(self) -> None:
        """Close the file."""
        self._transport.close()

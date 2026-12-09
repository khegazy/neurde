# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""`neurde/io/rollout/backends/protocol.py`: the protocols say what the writers take."""

from __future__ import annotations

import inspect

import pytest
from neurde.io.rollout.backends.adios2.paired import Adios2PairedForecastWriter
from neurde.io.rollout.backends.hdf5.paired import Hdf5PairedForecastWriter
from neurde.io.rollout.backends.protocol import PairedForecastWriter


@pytest.mark.parametrize(
    "writer", [Hdf5PairedForecastWriter, Adios2PairedForecastWriter]
)
def test_a_paired_writer_takes_the_arguments_its_protocol_names(
    writer: type[Hdf5PairedForecastWriter | Adios2PairedForecastWriter],
) -> None:
    protocol = inspect.signature(PairedForecastWriter.write_paired_forecast)
    written = inspect.signature(writer.write_paired_forecast)

    assert list(written.parameters) == list(protocol.parameters)

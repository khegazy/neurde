# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""Choosing a backend by name: `neurde/viz/figures/backends/base.py`."""

from __future__ import annotations

from typing import get_args

import pytest
from neurde.config.components.plots import FigureOutputConfig, PlotsConfig
from neurde.viz.figures.backends.base import BackendName, get_backend
from neurde.viz.figures.backends.matplotlib import MatplotlibBackend
from neurde.viz.figures.backends.plotly import PlotlyBackend
from tests.support.figures import BACKENDS


@pytest.mark.parametrize(
    ("name", "backend"),
    [
        pytest.param("matplotlib", MatplotlibBackend, id="matplotlib"),
        pytest.param("plotly", PlotlyBackend, id="plotly"),
    ],
)
def test_a_name_selects_its_backend(name: BackendName, backend: type) -> None:
    assert isinstance(get_backend(name), backend)


def test_every_backend_the_config_offers_can_be_selected() -> None:
    offered = get_args(PlotsConfig.model_fields["backend"].annotation)

    assert set(offered) == set(BACKENDS)


@pytest.mark.parametrize("name", BACKENDS)
def test_a_backend_carries_the_output_it_was_chosen_with(name: BackendName) -> None:
    output = FigureOutputConfig(format="pdf", dpi=72)

    assert get_backend(name, output).output == output
    assert get_backend(name).output == FigureOutputConfig()

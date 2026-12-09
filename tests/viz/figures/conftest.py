# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""Fixtures of the figure tests: a renderer that releases what it drew."""

from __future__ import annotations

from collections.abc import Iterator

import pytest
from neurde.viz.figures.backends.base import (
    Backend,
    BackendName,
    PlotFigure,
    get_backend,
)
from neurde.viz.figures.spec import FigureSpec
from tests.support.figures import Render


@pytest.fixture
def render() -> Iterator[Render]:
    """``render(name, spec)``: the figure the named backend draws; closed at
    teardown."""
    opened: list[tuple[Backend, PlotFigure]] = []

    def draw(name: BackendName, spec: FigureSpec) -> PlotFigure:
        backend = get_backend(name)
        figure = backend.render(spec)
        opened.append((backend, figure))
        return figure

    yield draw
    for backend, figure in opened:
        backend.close(figure)

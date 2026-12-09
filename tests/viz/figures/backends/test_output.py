# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The files a backend writes: `Backend.save` writes the format of the path's suffix, at
the ``dpi`` of the backend's `FigureOutputConfig`, for both backends. matplotlib is
fast; Plotly drives a browser, so its cases are ``slow`` (and share one session).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from neurde.config.components.plots import FigureFormat, FigureOutputConfig
from neurde.viz.figures.backends.base import BackendName, get_backend, save_figure
from neurde.viz.figures.build.heatmap import heatmap_figure
from neurde.viz.figures.spec import FigureSpec
from PIL import Image

FORMATS: list[FigureFormat] = ["png", "jpg", "svg", "pdf"]
MAGIC = {"png": b"\x89PNG", "jpg": b"\xff\xd8\xff", "pdf": b"%PDF"}
HEAD_BYTES = 1024
SMOOTH_FIELD_BYTES = 120_000


def a_spec() -> FigureSpec:
    y, x = np.mgrid[0:5, 0:7]
    return heatmap_figure(np.sin(x) * np.cos(y), title="field")


def smooth_field_spec(n: int) -> FigureSpec:
    y, x = np.mgrid[0:n, 0:n] / n
    return heatmap_figure(np.sin(6 * x) * np.cos(4 * y), title="field")


def write(
    name: BackendName, output: FigureOutputConfig, directory: Path, stem: str = "figure"
) -> Path:
    backend = get_backend(name, output)
    path = backend.output.path(directory, stem)
    save_figure(backend, a_spec(), path)
    return path


def is_written_as(path: Path, fmt: FigureFormat) -> bool:
    """The file holds the format its suffix names (an SVG is XML with an ``<svg``)."""
    head = path.read_bytes()[:HEAD_BYTES]
    if fmt == "svg":
        return b"<svg" in head
    return head.startswith(MAGIC[fmt])


def width(path: Path) -> int:
    with Image.open(path) as image:
        return image.width


@pytest.mark.parametrize("fmt", FORMATS)
def test_matplotlib_writes_the_format_of_the_output(
    fmt: FigureFormat, tmp_path: Path
) -> None:
    path = write("matplotlib", FigureOutputConfig(format=fmt), tmp_path)

    assert path.suffix == f".{fmt}"
    assert path.stat().st_size > 0
    assert is_written_as(path, fmt)


def test_matplotlib_draws_a_png_at_the_dpi_of_the_output(tmp_path: Path) -> None:
    coarse = write("matplotlib", FigureOutputConfig(dpi=60), tmp_path, "a")
    fine = write("matplotlib", FigureOutputConfig(dpi=120), tmp_path, "b")

    assert width(fine) == pytest.approx(2 * width(coarse), rel=0.03)


def test_a_matplotlib_jpg_has_no_transparency(tmp_path: Path) -> None:
    path = write("matplotlib", FigureOutputConfig(format="jpg"), tmp_path)

    with Image.open(path) as image:
        assert image.mode == "RGB"


@pytest.mark.parametrize("fmt", ["svg", "pdf"])
def test_a_matplotlib_heatmap_stays_small_as_a_vector_file(
    fmt: FigureFormat, tmp_path: Path
) -> None:
    """The heatmap is an image inside the file, not a polygon per cell."""
    backend = get_backend("matplotlib", FigureOutputConfig(format=fmt))
    path = backend.output.path(tmp_path, "figure")

    save_figure(backend, smooth_field_spec(256), path)

    assert path.stat().st_size < SMOOTH_FIELD_BYTES


@pytest.mark.slow
def test_plotly_writes_every_format_of_the_output(tmp_path: Path) -> None:
    backend = get_backend("plotly")
    with backend.session():
        for fmt in FORMATS:
            sized = get_backend("plotly", FigureOutputConfig(format=fmt))
            path = sized.output.path(tmp_path, "figure")
            save_figure(sized, a_spec(), path)

            assert path.stat().st_size > 0
            assert is_written_as(path, fmt)


@pytest.mark.slow
def test_plotly_draws_a_png_at_the_dpi_of_the_output(tmp_path: Path) -> None:
    with get_backend("plotly").session():
        coarse_path = write("plotly", FigureOutputConfig(dpi=60), tmp_path, "a")
        fine_path = write("plotly", FigureOutputConfig(dpi=120), tmp_path, "b")

    assert width(fine_path) == pytest.approx(2 * width(coarse_path), abs=1)


@pytest.mark.slow
def test_a_plotly_jpg_has_no_transparency(tmp_path: Path) -> None:
    path = write("plotly", FigureOutputConfig(format="jpg"), tmp_path)

    with Image.open(path) as image:
        assert image.mode == "RGB"

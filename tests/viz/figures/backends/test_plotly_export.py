# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
How the Plotly backend writes figures: `PlotlyBackend.save` and `PlotlyBackend.session`.

Export goes through Kaleido and a headless browser, an external system. The fast tests
replace it by a recorder (`plotly_with_a_recorded_kaleido`) and read what Plotly asked
of it: the format and scale of every image, and when the browser was started and
stopped. The ``slow`` tests drive the real browser.
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import psutil
import pytest
from neurde.config.components.plots import FigureOutputConfig
from neurde.viz.figures.backends.base import get_backend, save_figure
from neurde.viz.figures.backends.plotly import PlotlyBackend
from neurde.viz.figures.build.comparison import ComparisonOptions, comparison_figure
from neurde.viz.figures.build.heatmap import heatmap_figure
from neurde.viz.figures.spec import FigureSpec
from tests.support.externals import (
    plotly_with_a_recorded_kaleido,
    plotly_without_a_browser,
)

SLAB = np.arange(12, dtype=np.float64).reshape(3, 4) ** 2
SPEC = heatmap_figure(SLAB)


def a_comparison() -> FigureSpec:
    data = np.random.default_rng(0).standard_normal((1, 8))
    return comparison_figure([data, data], "t", ComparisonOptions())


def save_three(backend: PlotlyBackend, directory: Path) -> list[Path]:
    paths = [backend.output.path(directory, f"fig{i}") for i in range(3)]
    for path in paths:
        save_figure(backend, SPEC, path)
    return paths


def chrome_processes() -> list[psutil.Process]:
    """The browsers this process started: Kaleido's Chrome is its child."""
    return [
        child
        for child in psutil.Process().children(recursive=True)
        if "chrom" in " ".join(child.cmdline()).lower()
    ]


def test_closing_a_figure_leaves_it_as_it_was() -> None:
    backend = PlotlyBackend()
    fig = backend.render(SPEC)

    backend.close(fig)

    np.testing.assert_array_equal(fig.data[0].z, SLAB)


def test_a_figure_of_another_backend_is_refused(tmp_path: Path) -> None:
    other = get_backend("matplotlib").render(SPEC)
    try:
        with pytest.raises(TypeError, match="not a plotly figure"):
            get_backend("plotly").save(other, tmp_path / "x.png")
    finally:
        get_backend("matplotlib").close(other)


def test_a_failed_export_says_how_to_get_a_working_backend(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    plotly_without_a_browser(monkeypatch)

    with pytest.raises(RuntimeError, match="static image"):
        save_figure(get_backend("plotly"), a_comparison(), tmp_path / "z.png")


# --- the request to the browser ------------------------------------------------------


@pytest.mark.parametrize(
    ("suffix", "dpi", "expected_format", "expected_scale"),
    [
        ("png", 150, "png", 1.5),
        ("jpg", 100, "jpg", 1.0),
        ("png", 300, "png", 3.0),
        ("svg", 300, "svg", 1.0),
        ("pdf", 300, "pdf", 1.0),
    ],
)
def test_a_figure_is_asked_for_in_the_format_of_its_suffix_at_a_scale_of_its_dpi(
    suffix: str,
    dpi: int,
    expected_format: str,
    expected_scale: float,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = plotly_with_a_recorded_kaleido(monkeypatch)
    backend = get_backend("plotly", FigureOutputConfig(dpi=dpi))

    save_figure(backend, SPEC, tmp_path / f"fig.{suffix}")

    (request,) = calls.named("image")
    assert (request["format"], request["scale"]) == (expected_format, expected_scale)


# --- one browser for a session -------------------------------------------------------


def test_without_a_session_every_image_is_its_own_browser(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = plotly_with_a_recorded_kaleido(monkeypatch)

    save_three(PlotlyBackend(), tmp_path)

    assert [event for event, _ in calls.events] == ["image"] * 3


def test_a_session_keeps_one_browser_for_all_the_images_it_saves(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = plotly_with_a_recorded_kaleido(monkeypatch)
    backend = PlotlyBackend()

    with backend.session():
        save_three(backend, tmp_path)

    assert [event for event, _ in calls.events] == [
        "start",
        "image",
        "image",
        "image",
        "stop",
    ]


def test_a_session_that_saves_nothing_starts_no_browser(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = plotly_with_a_recorded_kaleido(monkeypatch)

    with PlotlyBackend().session():
        pass

    assert calls.events == []


def test_sessions_nest_and_the_browser_stops_when_the_outermost_one_ends(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = plotly_with_a_recorded_kaleido(monkeypatch)
    backend = PlotlyBackend()

    with backend.session():
        save_figure(backend, SPEC, tmp_path / "a.png")
        with PlotlyBackend().session():
            save_figure(backend, SPEC, tmp_path / "b.png")
        assert calls.named("stop") == []
        save_figure(backend, SPEC, tmp_path / "c.png")

    assert [event for event, _ in calls.events] == [
        "start",
        "image",
        "image",
        "image",
        "stop",
    ]


def test_a_session_ended_by_an_error_stops_the_browser(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = plotly_with_a_recorded_kaleido(monkeypatch)
    backend = PlotlyBackend()

    with pytest.raises(ZeroDivisionError):
        with backend.session():
            save_figure(backend, SPEC, tmp_path / "a.png")
            raise ZeroDivisionError

    assert len(calls.named("stop")) == 1


def test_the_images_after_a_session_get_a_browser_of_their_own_again(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = plotly_with_a_recorded_kaleido(monkeypatch)
    backend = PlotlyBackend()
    with backend.session():
        save_figure(backend, SPEC, tmp_path / "a.png")

    save_figure(backend, SPEC, tmp_path / "b.png")
    with backend.session():
        save_figure(backend, SPEC, tmp_path / "c.png")

    assert [event for event, _ in calls.events] == [
        "start",
        "image",
        "stop",
        "image",
        "start",
        "image",
        "stop",
    ]


# --- the real browser ----------------------------------------------------------------


@pytest.mark.slow
def test_three_figures_saved_in_a_session_are_three_files_and_the_browser_is_released(
    tmp_path: Path,
) -> None:
    backend = PlotlyBackend()
    assert chrome_processes() == []

    with backend.session():
        paths = save_three(backend, tmp_path)
        running = len(chrome_processes())

    deadline = time.monotonic() + 20.0
    while chrome_processes() and time.monotonic() < deadline:
        time.sleep(0.2)
    assert [path.read_bytes()[:4] for path in paths] == [b"\x89PNG"] * 3
    assert running > 0
    assert chrome_processes() == []


@pytest.mark.slow
def test_a_session_saves_many_figures_faster_than_a_browser_for_each(
    tmp_path: Path,
) -> None:
    backend = PlotlyBackend()
    spec = a_comparison()

    started = time.perf_counter()
    for i in range(4):
        save_figure(backend, spec, tmp_path / f"alone{i}.png")
    alone = time.perf_counter() - started
    started = time.perf_counter()
    with backend.session():
        for i in range(4):
            save_figure(backend, spec, tmp_path / f"shared{i}.png")
    shared = time.perf_counter() - started

    assert shared < 0.7 * alone

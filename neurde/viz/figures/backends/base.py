# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The backend contract, and the lookup of a backend by name.

It defines the ``Backend`` protocol that draws a ``FigureSpec``. ``get_backend`` returns
the backend that the ``plots.backend`` name selects. ``save_figure`` renders and
saves a spec.

Both backends and every figure caller import it. The contract sits apart from the
backends, so Plotly loads only when a caller asks for it.
"""

from __future__ import annotations

from contextlib import AbstractContextManager
from typing import TYPE_CHECKING, Literal, Protocol, overload

from neurde.config.components.plots import FigureOutputConfig
from neurde.utils.fs import PathLike
from neurde.viz.figures.spec import FigureSpec

if TYPE_CHECKING:
    import plotly.graph_objects as go
    from matplotlib.figure import Figure

    from neurde.viz.figures.backends.matplotlib import MatplotlibBackend
    from neurde.viz.figures.backends.plotly import PlotlyBackend

type PlotFigure = Figure | go.Figure
type BackendName = Literal["matplotlib", "plotly"]


class Backend(Protocol):
    """
    The protocol of a backend that draws a ``FigureSpec``.

    Every backend draws every element of the spec the same way. ``render`` touches
    neither the disk nor a browser. A figure belongs to the backend that rendered it,
    and ``save`` and ``close`` refuse the figure of another backend.

    Attributes:
        output: Format and resolution of the files the backend saves.
    """

    output: FigureOutputConfig

    def render(self, spec: FigureSpec) -> PlotFigure:
        """
        Draw a spec into a figure of this backend.

        Args:
            spec: The figure to draw.

        Returns:
            The figure, not yet saved.
        """
        ...

    def save(self, figure: PlotFigure, path: PathLike) -> None:
        """
        Write a figure to a file.

        The suffix of ``path`` sets the format (png, jpg, svg or pdf). The resolution is
        ``output.dpi``.

        Args:
            figure: A figure that this backend rendered.
            path: Destination file.
        """
        ...

    def session(self) -> AbstractContextManager[None]:
        """
        Return a context manager that holds what saving needs.

        The context holds it for the whole ``with`` block. A loop that saves many
        figures pays for it once. Plotly keeps one Kaleido browser running instead of
        starting one for each image. Matplotlib needs nothing. The context is
        re-entrant. On exit, also on an exception, it releases what it held.

        Returns:
            The context manager.
        """
        ...

    def close(self, figure: PlotFigure) -> None:
        """
        Release a figure after it is saved or handed to a tracker.

        Args:
            figure: A figure that this backend rendered.
        """
        ...


@overload
def get_backend(
    name: Literal["matplotlib"], output: FigureOutputConfig = ...
) -> MatplotlibBackend: ...
@overload
def get_backend(
    name: Literal["plotly"], output: FigureOutputConfig = ...
) -> PlotlyBackend: ...
@overload
def get_backend(name: BackendName, output: FigureOutputConfig = ...) -> Backend: ...
def get_backend(
    name: BackendName, output: FigureOutputConfig = FigureOutputConfig()
) -> Backend:
    """
    Return the backend with the given name.

    The backend writes its files as ``output`` says. The function imports Plotly only
    when the name asks for it.

    Args:
        name: ``"matplotlib"`` or ``"plotly"``.
        output: Format and resolution of the files the backend saves.

    Returns:
        A new backend object.
    """
    match name:
        case "matplotlib":
            from neurde.viz.figures.backends.matplotlib import MatplotlibBackend

            return MatplotlibBackend(output)
        case "plotly":
            from neurde.viz.figures.backends.plotly import PlotlyBackend

            return PlotlyBackend(output)


def save_figure(backend: Backend, spec: FigureSpec, path: PathLike) -> None:
    """
    Render a spec, write it to a file and release the figure.

    Args:
        backend: The backend that draws and saves the figure.
        spec: The figure to draw.
        path: Destination file.
    """
    figure = backend.render(spec)
    try:
        backend.save(figure, path)
    finally:
        backend.close(figure)

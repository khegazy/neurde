# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The figures of the periodic-flow analysis, from time series to correlations.

The analysis is :mod:`neurde.diagnostics.periodic`. The figures show the time series of
the flow statistics and the shell and 2-D cascade spectra. They also show the 3-D and
MHD energy spectra, the structure functions and the two-point correlations.

Each builder takes what the analysis computed, a dict for each recorded ``step``. It
returns a :class:`~neurde.viz.figures.spec.FigureSpec`. A step is one colour in every
panel of the figure and one row of its legend. A log axis cannot show a value that is
not positive or not finite. Such a value is a gap in its line, so every line of a panel
shares the ``x`` of the panel.

``neurde.diagnostics.periodic.writers`` imports these builders. They sit in the figure
package with the other builders, so the analysis code draws through the same spec and
backends.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np

from neurde.viz.figures.layout import sized_figure
from neurde.viz.figures.scale import line_limits, log_limits
from neurde.viz.figures.spec import (
    Dash,
    FigureSpec,
    LegendEntry,
    LinePanel,
    Panel,
    Series,
    XScale,
    YScale,
)

# The colours of the steps of a figure, in order (matplotlib's tab10).
STEP_COLORS: tuple[str, ...] = (
    "#1f77b4",
    "#ff7f0e",
    "#2ca02c",
    "#d62728",
    "#9467bd",
    "#8c564b",
    "#e377c2",
    "#7f7f7f",
    "#bcbd22",
    "#17becf",
)
# Widths (points) of the line of a step and of a power-law guide.
CURVE_WIDTH_PT = 2.2
GUIDE_WIDTH_PT = 2.5
# A spectrum's panel spans at most this many decades below its largest value; what is
# smaller is the noise floor of the field.
SPECTRUM_DECADES = 10.0
STRUCTURE_DECADES = 8.0
# The local-exponent ratio of the ESS panel is shown up to this value, and only where
# the exponent it divides by is above the second (near-singular at domain scale).
ESS_RATIO_TOP = 3.2
ESS_MIN_XI2 = 0.25
STATISTICS_COLUMNS = 3
STATISTICS_WIDTH_PT = 2.05
# Side (inches) of the square whose area a panel has, per figure.
PANEL_IN = 4.0
STATISTICS_PANEL_IN = 3.4
SHELL_PANEL_IN = 5.0
STRUCTURE_PANEL_IN = 4.6
CORRELATION_PANEL_IN = 4.2

# The scalar statistics of the time series figure: key, title, y label.
STATISTICS_PANELS: tuple[tuple[str, str, str], ...] = (
    ("kinetic_energy", "Kinetic energy", r"$K=\frac{1}{2}\langle u_i u_i\rangle$"),
    ("turbulent_mach", "Turbulent Mach number", r"$Ma_t$"),
    (
        "density_rms_fluctuation",
        "Density fluctuation RMS",
        r"$\sqrt{\langle(\rho-\langle\rho\rangle)^2\rangle}$",
    ),
    ("enstrophy", "Enstrophy", r"$\Omega = \frac{1}{2}\langle \omega^2 \rangle$"),
    ("mean_square_vorticity", "Mean-square vorticity", r"$\langle \omega^2 \rangle$"),
    ("palinstrophy", "Palinstrophy", r"$P$"),
    ("energy_dissipation_rate_2d", "2D energy dissipation", r"$2\nu\Omega$"),
    ("enstrophy_dissipation_rate", "Enstrophy dissipation", r"$2\nu P$"),
    (
        "vortex_stretching",
        "Vortex stretching",
        r"$\langle \omega_i S_{ij}\omega_j \rangle$",
    ),
    (
        "effective_viscosity_energy_ratio",
        "Effective viscosity from K",
        r"$\nu_{\mathrm{eff},K}/\nu$",
    ),
    (
        "effective_viscosity_enstrophy_ratio",
        "Effective viscosity from enstrophy",
        r"$\nu_{\mathrm{eff},\Omega}/\nu$",
    ),
    ("vorticity_rms", "Vorticity RMS", r"$\omega_{\mathrm{rms}}$"),
    (
        "divergence_vorticity_ratio",
        "Compressibility ratio",
        r"$\theta_{\mathrm{rms}}/\omega_{\mathrm{rms}}$",
    ),
    ("du_x_dx_skewness", r"$\partial_x u_x$ skewness", r"$S_3$"),
    ("du_x_dx_flatness", r"$\partial_x u_x$ flatness", r"$F_4$"),
    ("dissipation_rate", "Dissipation rate", r"$\varepsilon$"),
)


@dataclass(frozen=True)
class PowerLawGuide:
    """
    A dashed ``k^slope`` reference line drawn over a spectrum.

    Args:
        slope: Exponent of the power law.
        label: Legend text of the line.
        step: The recorded step whose spectrum anchors the line. ``None`` anchors it to
            the last step that has the spectrum.
        k_range: The wavenumbers the line is drawn over. ``None`` draws it over the
            whole spectrum.
        anchor: The wavenumber at which the line meets the spectrum. ``None`` takes the
            middle of its range.
        vertical_offset: Factor by which the line is lifted from the spectrum.
        color: Line colour.
    """

    slope: float
    label: str
    step: int | None = None
    k_range: tuple[float, float] | None = None
    anchor: float | None = None
    vertical_offset: float = 1.0
    color: str = "#262626"


def _positive(values: np.ndarray, above: np.ndarray) -> np.ndarray:
    """The ``values`` where positive and finite, else ``nan``, over ``above``."""
    values = np.asarray(values, dtype=np.float64)
    return np.where(np.isfinite(values) & (values > 0.0), values, np.nan)[above]


def _shared_x(axes: Sequence[np.ndarray]) -> np.ndarray:
    first = np.asarray(axes[0], dtype=np.float64)
    if any(a.shape != first.shape or not np.array_equal(a, first) for a in axes):
        raise ValueError("the steps of one figure share one x axis")
    return first


def _colors(steps: Sequence[int]) -> dict[int, str]:
    return {
        step: STEP_COLORS[i % len(STEP_COLORS)] for i, step in enumerate(sorted(steps))
    }


def _step_label(step: int) -> str:
    return rf"$t={step}$"


def _step_legend(colors: Mapping[int, str], drawn: set[int]) -> list[LegendEntry]:
    return [
        LegendEntry(_step_label(step), colors[step], "line") for step in sorted(drawn)
    ]


def _curve(
    step: int, colors: Mapping[int, str], values: np.ndarray, *, drawn: set[int]
) -> list[Series]:
    """The line of ``step`` over a panel, if it has a value to show there."""
    if not np.isfinite(values).any():
        return []
    drawn.add(step)
    return [Series(_step_label(step), values, colors[step], width=CURVE_WIDTH_PT)]


def _line_panel(
    title: str,
    xlabel: str,
    ylabel: str,
    x: np.ndarray,
    series: Sequence[Series],
    *,
    x_scale: XScale = "log",
    y_scale: YScale = "log",
    max_decades: float = SPECTRUM_DECADES,
    y_lim: tuple[float, float] | None = None,
) -> LinePanel:
    """
    A panel of ``series`` over ``x``, with a log y axis when a value is positive.

    The axis spans at most ``max_decades`` below the largest value. Otherwise the axis
    is linear, from :func:`~neurde.viz.figures.scale.line_limits` of the data, or
    ``0..1`` with none.

    Returns:
        The line panel.
    """
    values = [s.values for s in series]
    if y_scale == "log" and any(np.any(v > 0.0) for v in values):
        limits = y_lim or log_limits(values, max_decades=max_decades)
    else:
        y_scale = "linear"
        limits = y_lim or (line_limits(values) if values else (0.0, 1.0))
    return LinePanel(
        title=title,
        x=x,
        series=tuple(series),
        y_lim=limits,
        y_scale=y_scale,
        xlabel=xlabel,
        ylabel=ylabel,
        x_scale=x_scale,
    )


def _guide(
    guide: PowerLawGuide | None,
    spectra: Mapping[int, Mapping[str, np.ndarray]],
    key: str,
    k: np.ndarray,
    above: np.ndarray,
) -> Series | None:
    """
    The ``guide`` line over the spectrum ``key`` of its anchor step.

    The anchor step is ``guide.step``, else the last step that has the spectrum. The
    line runs over the wavenumbers ``k`` that are ``above`` 0.

    Returns:
        The line, or ``None`` where there is no guide or too few points to anchor it.
    """
    if guide is None:
        return None
    reference: np.ndarray | None = None
    for step, spectrum in sorted(spectra.items()):
        if key not in spectrum or guide.step not in (None, step):
            continue
        values = _positive(spectrum[key], above)
        if np.isfinite(values).any():
            reference = values
    if reference is None:
        return None
    keep = np.isfinite(reference)
    if guide.k_range is not None:
        keep &= (k >= guide.k_range[0]) & (k <= guide.k_range[1])
    if np.count_nonzero(keep) < 2:
        return None
    k_kept, y_kept = k[keep], reference[keep]
    if guide.anchor is None:
        at = len(k_kept) // 2
    else:
        at = int(np.argmin(np.abs(k_kept - guide.anchor)))
    values = np.full(k.shape, np.nan)
    values[keep] = (
        y_kept[at] * guide.vertical_offset * (k_kept / k_kept[at]) ** guide.slope
    )
    return Series(guide.label, values, guide.color, dash="dash", width=GUIDE_WIDTH_PT)


def _guide_legend(guides: Sequence[Series]) -> list[LegendEntry]:
    return [LegendEntry(g.label, g.color, "line", dash=g.dash) for g in guides]


def _grid(
    panels: Sequence[Panel | None], columns: int
) -> tuple[tuple[Panel | None, ...], ...]:
    """``panels`` in rows of ``columns``, the last row padded with empty cells."""
    padded = [*panels, *[None] * (-len(panels) % columns)]
    return tuple(tuple(padded[i : i + columns]) for i in range(0, len(padded), columns))


def statistics_figure(series: Mapping[str, np.ndarray]) -> FigureSpec:
    """
    Build the figure of the scalar statistics over the recorded steps.

    Each statistic has one panel. A statistic with no finite value is an empty panel.

    Args:
        series: The statistics by key, one value for each recorded step, with the steps
            under ``"step"``. It is the first result of
            :func:`~neurde.diagnostics.periodic.analyze.analyze_rollout`.

    Returns:
        The figure spec.
    """
    step = np.asarray(series["step"], dtype=np.float64)
    panels: list[Panel | None] = []
    for key, title, ylabel in STATISTICS_PANELS:
        values = series.get(key)
        line: list[Series] = []
        if values is not None and np.isfinite(values).any():
            line = [
                Series(
                    title,
                    np.asarray(values, dtype=np.float64),
                    STEP_COLORS[0],
                    width=STATISTICS_WIDTH_PT,
                )
            ]
        panels.append(
            _line_panel(
                title, "step", ylabel, step, line, x_scale="linear", y_scale="linear"
            )
        )
    return sized_figure(
        _grid(panels, STATISTICS_COLUMNS),
        panel_in=STATISTICS_PANEL_IN,
        title="Periodic flow diagnostics",
        shared_axes=False,
    )


def shell_spectra_figure(
    spectra: Mapping[int, tuple[np.ndarray, np.ndarray]],
) -> FigureSpec:
    """
    Build the figure of the integer-shell energy spectrum ``E(k)`` at each step.

    The axes are logarithmic. The function raises ``ValueError`` if the steps do not
    share one shell axis.

    Args:
        spectra: For each recorded step, the shells and the energy of each shell.

    Returns:
        The figure spec.
    """
    colors = _colors(list(spectra))
    shells = _shared_x([np.asarray(shell) for shell, _ in spectra.values()])
    above = shells > 0.0
    drawn: set[int] = set()
    curves = [
        curve
        for step, (_, energy) in sorted(spectra.items())
        for curve in _curve(step, colors, _positive(energy, above), drawn=drawn)
    ]
    panel = _line_panel("Shell energy spectrum", "$k$", "$E(k)$", shells[above], curves)
    return sized_figure(
        ((panel,),),
        panel_in=SHELL_PANEL_IN,
        legend=tuple(_step_legend(colors, drawn)),
        shared_axes=False,
    )


def structure_functions_figure(
    structures: Mapping[int, Mapping[str, np.ndarray]],
) -> FigureSpec:
    """
    Build the figure of the structure functions at each step.

    The panels show the structure functions ``S_2(r)`` and ``S_4(r)``, the local
    exponent ``xi_2(r)`` and the ESS ratio ``xi_4 / xi_2``
    (:func:`inertial_range_statistics`). The function raises ``ValueError`` if the steps
    do not share one separation axis.

    Args:
        structures: For each recorded step, the arrays ``separation``, ``S2``, ``S4``,
            ``xi2`` and ``ess_xi4_over_xi2`` by key.

    Returns:
        The figure spec.
    """
    colors = _colors(list(structures))
    r = _shared_x([np.asarray(s["separation"]) for s in structures.values()])
    above = r > 0.0
    drawn: set[int] = set()

    def lines(key: str, *, floor: float = 0.0, ess: bool = False) -> list[Series]:
        out: list[Series] = []
        for step, stats in sorted(structures.items()):
            if key not in stats:
                continue
            values = np.asarray(stats[key], dtype=np.float64)
            ok = np.isfinite(values) & (values > floor)
            if ess:
                # Domain-scale separations make xi_2 nearly singular: no ratio there.
                xi2 = np.asarray(stats.get("xi2", np.nan), dtype=np.float64)
                ok &= np.isfinite(xi2) & (xi2 > ESS_MIN_XI2)
            out += _curve(
                step, colors, np.where(ok, values, np.nan)[above], drawn=drawn
            )
        return out

    def panel(
        title: str,
        ylabel: str,
        series: list[Series],
        *,
        y_scale: YScale = "log",
        max_decades: float = STRUCTURE_DECADES,
        y_lim: tuple[float, float] | None = None,
    ) -> LinePanel:
        return _line_panel(
            title,
            "$r$",
            ylabel,
            r[above],
            series,
            y_scale=y_scale,
            max_decades=max_decades,
            y_lim=y_lim,
        )

    exponent = lines("xi2")
    xi2_top = line_limits([s.values for s in exponent])[1] if exponent else 1.0
    panels = (
        (
            panel("Second-order structure function", "$S_2(r)$", lines("S2")),
            panel("Fourth-order structure function", "$S_4(r)$", lines("S4")),
        ),
        (
            panel(
                "Local exponent",
                r"$\xi_2(r)$",
                exponent,
                y_scale="linear",
                y_lim=(0.0, xi2_top),
            ),
            panel(
                "ESS exponent ratio",
                r"$\xi_4(r) / \xi_2(r)$",
                lines("ess_xi4_over_xi2", floor=-np.inf, ess=True),
                y_scale="linear",
                y_lim=(0.0, ESS_RATIO_TOP),
            ),
        ),
    )
    return sized_figure(
        panels,
        panel_in=STRUCTURE_PANEL_IN,
        legend=tuple(_step_legend(colors, drawn)),
        shared_axes=False,
    )


def correlations_figure(
    correlations: Mapping[int, Mapping[str, np.ndarray]],
) -> FigureSpec:
    """
    Build the figure of the two-point velocity correlation at each step.

    One panel shows ``R_uu(r)`` as it is and one divides it by ``R_uu(0)``
    (:func:`two_point_correlation`). The function raises ``ValueError`` if the steps do
    not share one separation axis.

    Args:
        correlations: For each recorded step, the arrays ``separation``,
            ``two_point_correlation`` and ``normalized_two_point_correlation`` by key.

    Returns:
        The figure spec.
    """
    colors = _colors(list(correlations))
    r = _shared_x([np.asarray(s["separation"]) for s in correlations.values()])
    drawn: set[int] = set()

    def panel(title: str, ylabel: str, key: str) -> LinePanel:
        curves = [
            curve
            for step, stats in sorted(correlations.items())
            if key in stats
            for curve in _curve(
                step, colors, np.asarray(stats[key], dtype=np.float64), drawn=drawn
            )
        ]
        return _line_panel(
            title, "$r$", ylabel, r, curves, x_scale="linear", y_scale="linear"
        )

    panels = (
        panel("Two-point velocity correlation", "$R_{uu}(r)$", "two_point_correlation"),
        panel(
            "Normalized two-point correlation",
            "$R_{uu}(r) / R_{uu}(0)$",
            "normalized_two_point_correlation",
        ),
    )
    return sized_figure(
        (panels,),
        panel_in=CORRELATION_PANEL_IN,
        legend=tuple(_step_legend(colors, drawn)),
        shared_axes=False,
    )


def _spectrum_panel(
    spectra: Mapping[int, Mapping[str, np.ndarray]],
    colors: Mapping[int, str],
    k: np.ndarray,
    key: str,
    *,
    title: str,
    ylabel: str,
    drawn: set[int],
    log_y: bool,
    guide: Series | None = None,
) -> LinePanel:
    """The panel of the field ``key`` of every step, over ``k`` above 0."""
    above = k > 0.0
    curves = [
        curve
        for step, spectrum in sorted(spectra.items())
        if key in spectrum
        for curve in _curve(step, colors, _positive(spectrum[key], above), drawn=drawn)
    ]
    if guide is not None:
        curves.append(guide)
    return _line_panel(
        title, "$k$", ylabel, k[above], curves, y_scale="log" if log_y else "linear"
    )


def _wavenumbers(spectra: Mapping[int, Mapping[str, np.ndarray]]) -> np.ndarray:
    """The wavenumbers every step of ``spectra`` is sampled at."""
    return _shared_x([np.asarray(s["wavenumber"]) for s in spectra.values()])


def cascade_spectra_figure(
    cascade_spectra: Mapping[int, Mapping[str, np.ndarray]],
    *,
    energy_guide: PowerLawGuide | None = None,
    enstrophy_guide: PowerLawGuide | None = None,
) -> FigureSpec:
    """
    Build the figure of the 2-D energy and enstrophy spectra at each step.

    The spectra are ``E(k)`` and ``Z(k)``. When the transfer rates were given, the
    figure adds the spectra compensated by the Kraichnan--Batchelor power laws below
    them (:func:`two_dimensional_cascade_spectra`). The guide lines go over the spectra.
    The function raises ``ValueError`` if the steps do not share one wavenumber axis.

    Args:
        cascade_spectra: For each recorded step, the arrays ``wavenumber``,
            ``energy_spectrum`` and ``enstrophy_spectrum`` by key, and the compensated
            spectra when present.
        energy_guide: Power-law guide over the energy spectrum, or ``None`` for none.
        enstrophy_guide: Power-law guide over the enstrophy spectrum, or ``None`` for
            none.

    Returns:
        The figure spec.
    """
    colors = _colors(list(cascade_spectra))
    k = _wavenumbers(cascade_spectra)
    above = k > 0.0
    drawn: set[int] = set()
    energy_line = _guide(
        energy_guide, cascade_spectra, "energy_spectrum", k[above], above
    )
    enstrophy_line = _guide(
        enstrophy_guide, cascade_spectra, "enstrophy_spectrum", k[above], above
    )

    def panel(
        key: str, title: str, ylabel: str, *, log_y: bool, guide: Series | None = None
    ) -> LinePanel:
        return _spectrum_panel(
            cascade_spectra,
            colors,
            k,
            key,
            title=title,
            ylabel=ylabel,
            drawn=drawn,
            log_y=log_y,
            guide=guide,
        )

    panels: list[Panel | None] = [
        panel(
            "energy_spectrum",
            "2D energy spectrum",
            "$E(k)$",
            log_y=True,
            guide=energy_line,
        ),
        panel(
            "enstrophy_spectrum",
            "2D enstrophy spectrum",
            "$Z(k)$",
            log_y=True,
            guide=enstrophy_line,
        ),
    ]
    compensated = (
        "inverse_energy_cascade_compensated",
        "direct_enstrophy_cascade_compensated",
    )
    if any(key in s for s in cascade_spectra.values() for key in compensated):
        panels += [
            panel(
                compensated[0],
                "Compensated inverse-energy range",
                r"$E(k) k^{5/3} / \varepsilon^{2/3}$",
                log_y=False,
            ),
            panel(
                compensated[1],
                "Compensated direct-enstrophy range",
                r"$E(k) k^3 / \eta^{2/3}$",
                log_y=False,
            ),
        ]
    guides = [g for g in (energy_line, enstrophy_line) if g is not None]
    return sized_figure(
        _grid(panels, 2),
        panel_in=PANEL_IN,
        legend=tuple([*_step_legend(colors, drawn), *_guide_legend(guides)]),
        shared_axes=False,
    )


# The energy of an MHD flow and its two parts: key, label, colour, dash.
MHD_SPLIT: tuple[tuple[str, str, str, Dash], ...] = (
    ("energy_spectrum", r"$E_u(k)+E_B(k)$", "#262626", "solid"),
    ("kinetic_energy_spectrum", r"$E_u(k)$", "#1f77b4", "dash"),
    ("magnetic_energy_spectrum", r"$E_B(k)$", "#d62728", "dot"),
)
FAMILY_TITLES = {
    "three_dimensional_energy": "3D energy spectrum",
    "mhd_energy": "MHD total energy spectrum",
}


def energy_spectra_figure(
    energy_spectra: Mapping[int, Mapping[str, np.ndarray]],
    *,
    spectrum_family: str = "three_dimensional_energy",
    energy_guide: PowerLawGuide | None = None,
) -> FigureSpec:
    """
    Build the figure of the energy spectrum of a 3-D or MHD flow at each step.

    The figure adds the Kolmogorov-compensated spectrum when there is one. For an MHD
    flow it also splits the energy of the last step into the kinetic and the magnetic
    part (:func:`flow_energy_spectra`). The function raises ``ValueError`` if the steps
    do not share one wavenumber axis.

    Args:
        energy_spectra: For each recorded step, the arrays ``wavenumber`` and
            ``energy_spectrum`` by key. Optional arrays are
            ``kolmogorov_compensated_energy_spectrum``, ``kinetic_energy_spectrum`` and
            ``magnetic_energy_spectrum``.
        spectrum_family: ``"three_dimensional_energy"`` or ``"mhd_energy"``. It sets the
            title of the first panel.
        energy_guide: Power-law guide over the energy spectrum, or ``None`` for none.

    Returns:
        The figure spec.
    """
    colors = _colors(list(energy_spectra))
    k = _wavenumbers(energy_spectra)
    above = k > 0.0
    drawn: set[int] = set()
    guide = _guide(energy_guide, energy_spectra, "energy_spectrum", k[above], above)

    def panel(
        key: str,
        title: str,
        ylabel: str,
        *,
        log_y: bool,
        guide: Series | None = None,
    ) -> LinePanel:
        return _spectrum_panel(
            energy_spectra,
            colors,
            k,
            key,
            title=title,
            ylabel=ylabel,
            drawn=drawn,
            log_y=log_y,
            guide=guide,
        )

    panels: list[LinePanel] = [
        panel(
            "energy_spectrum",
            FAMILY_TITLES.get(spectrum_family, "Energy spectrum"),
            "$E(k)$",
            log_y=True,
            guide=guide,
        )
    ]
    compensated = "kolmogorov_compensated_energy_spectrum"
    if any(compensated in s for s in energy_spectra.values()):
        panels.append(
            panel(
                compensated,
                "Compensated energy spectrum",
                r"$E(k) k^{5/3} / \varepsilon^{2/3}$",
                log_y=False,
            )
        )
    split_legend: list[LegendEntry] = []
    if any("magnetic_energy_spectrum" in s for s in energy_spectra.values()):
        latest = max(energy_spectra)
        last = energy_spectra[latest]
        split = [
            Series(label, values, color, dash=dash, width=CURVE_WIDTH_PT)
            for key, label, color, dash in MHD_SPLIT
            if key in last
            for values in [_positive(last[key], above)]
            if np.isfinite(values).any()
        ]
        panels.append(
            _line_panel(
                rf"MHD energy split, $t={latest}$", "$k$", "$E(k)$", k[above], split
            )
        )
        split_legend = [
            LegendEntry(s.label, s.color, "line", dash=s.dash) for s in split
        ]
    guides = [] if guide is None else [guide]
    return sized_figure(
        (tuple(panels),),
        panel_in=PANEL_IN,
        legend=tuple(
            [*_step_legend(colors, drawn), *_guide_legend(guides), *split_legend]
        ),
        shared_axes=False,
    )

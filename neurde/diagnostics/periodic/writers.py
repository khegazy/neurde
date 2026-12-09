# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Writers of the periodic-flow diagnostics as CSV, NPZ and figure files.

Each writer takes the result of one analysis function of ``analyze`` and returns the
path of each file it wrote.

Only this file and ``run.py`` import ``neurde.viz``. The analysis files do not, so a
computation never loads the figure layer.
"""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

from neurde.utils.fs import PathLike, as_path, ensure_dir
from neurde.viz.figures.backends.base import Backend, save_figure
from neurde.viz.figures.build.periodic_flow import (
    PowerLawGuide,
    cascade_spectra_figure,
    correlations_figure,
    energy_spectra_figure,
    shell_spectra_figure,
    statistics_figure,
    structure_functions_figure,
)
from neurde.viz.figures.spec import FigureSpec


def _save_figure(backend: Backend, spec: FigureSpec, out_dir: Path, stem: str) -> Path:
    """Write ``spec`` as ``<out_dir>/<stem>`` in the backend's file format."""
    path = backend.output.path(out_dir, stem)
    save_figure(backend, spec, path)
    return path


def write_statistics_csv(path: PathLike, series: dict[str, np.ndarray]) -> None:
    """
    Write the scalar time-series statistics to a CSV file.

    The header row lists ``step`` first and the other names in sorted order. Each row
    holds one entry of every series. The function creates the parent directory.

    Args:
        path: The CSV file to write.
        series: The statistics by name, as arrays of equal length. It must hold
            ``step``.
    """
    out_path = as_path(path)
    ensure_dir(out_path.parent)
    keys = ["step"] + [key for key in sorted(series) if key != "step"]
    n_rows = len(series["step"])
    with out_path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(keys)
        for i in range(n_rows):
            writer.writerow([series[key][i] for key in keys])


def write_outputs(
    out_dir: PathLike,
    series: dict[str, np.ndarray],
    spectra: dict[int, tuple[np.ndarray, np.ndarray]],
    *,
    backend: Backend | None = None,
    output_prefix: str = "flow",
) -> dict[str, Path]:
    """
    Write the statistics, the shell spectra and, given a backend, their figures.

    The files are ``<output_prefix>_statistics.csv``, ``<output_prefix>_statistics.npz``
    and ``<output_prefix>_energy_spectra.npz``. The spectra file holds ``k_<step>`` and
    ``E_<step>`` for each slot.

    Args:
        out_dir: The output directory. The function creates it.
        series: The statistics by name, from ``analyze_rollout``.
        spectra: The shells and the energy for each slot, from ``analyze_rollout``.
        backend: The figure backend. ``None`` writes no figure.
        output_prefix: The prefix of every file name.

    Returns:
        The path of each file, keyed ``statistics_csv``, ``statistics_npz`` and
        ``spectra_npz``. With a backend, the keys ``statistics_figure`` and
        ``spectrum_figure`` follow.
    """
    out_path = ensure_dir(out_dir)
    outputs: dict[str, Path] = {}

    stats_csv = out_path / f"{output_prefix}_statistics.csv"
    write_statistics_csv(stats_csv, series)
    outputs["statistics_csv"] = stats_csv

    stats_npz = out_path / f"{output_prefix}_statistics.npz"
    np.savez_compressed(stats_npz, allow_pickle=False, **series)
    outputs["statistics_npz"] = stats_npz

    spectrum_payload = {}
    for step, (shells, energy) in spectra.items():
        spectrum_payload[f"k_{step}"] = shells
        spectrum_payload[f"E_{step}"] = energy
    spectra_npz = out_path / f"{output_prefix}_energy_spectra.npz"
    np.savez_compressed(spectra_npz, allow_pickle=False, **spectrum_payload)
    outputs["spectra_npz"] = spectra_npz

    if backend is not None:
        outputs["statistics_figure"] = _save_figure(
            backend, statistics_figure(series), out_path, f"{output_prefix}_statistics"
        )
        outputs["spectrum_figure"] = _save_figure(
            backend,
            shell_spectra_figure(spectra),
            out_path,
            f"{output_prefix}_energy_spectrum",
        )
    return outputs


def write_structure_outputs(
    out_dir: PathLike,
    structures: dict[int, dict[str, np.ndarray]],
    *,
    output_prefix: str = "flow",
    backend: Backend | None = None,
) -> dict[str, Path]:
    """
    Write the inertial-range structure functions and, given a backend, their figure.

    The NPZ file holds each statistic of each slot as ``<name>_<step>``. An empty
    ``structures`` writes nothing.

    Args:
        out_dir: The output directory. The function creates it.
        structures: The statistics of each slot, from
            ``analyze_rollout_structure_functions``.
        output_prefix: The prefix of every file name.
        backend: The figure backend. ``None`` writes no figure.

    Returns:
        The path of each file, keyed ``structure_functions_npz`` and, with a backend,
        ``structure_functions_figure``. The dict is empty when ``structures`` is empty.
    """
    if not structures:
        return {}

    out_path = ensure_dir(out_dir)
    outputs: dict[str, Path] = {}

    payload = {}
    for step, stats in structures.items():
        for key, value in stats.items():
            payload[f"{key}_{step}"] = value
    structure_npz = out_path / f"{output_prefix}_structure_functions.npz"
    np.savez_compressed(structure_npz, allow_pickle=False, **payload)
    outputs["structure_functions_npz"] = structure_npz

    if backend is not None:
        outputs["structure_functions_figure"] = _save_figure(
            backend,
            structure_functions_figure(structures),
            out_path,
            f"{output_prefix}_structure_functions",
        )
    return outputs


def write_correlation_outputs(
    out_dir: PathLike,
    correlations: dict[int, dict[str, np.ndarray]],
    *,
    output_prefix: str = "flow",
    backend: Backend | None = None,
) -> dict[str, Path]:
    """
    Write the two-point correlations and, given a backend, their figure.

    The NPZ file holds each statistic of each slot as ``<name>_<step>``. An empty
    ``correlations`` writes nothing.

    Args:
        out_dir: The output directory. The function creates it.
        correlations: The statistics of each slot, from
            ``analyze_rollout_two_point_correlations``.
        output_prefix: The prefix of every file name.
        backend: The figure backend. ``None`` writes no figure.

    Returns:
        The path of each file, keyed ``two_point_correlations_npz`` and, with a backend,
        ``two_point_correlations_figure``. The dict is empty when ``correlations`` is
        empty.
    """
    if not correlations:
        return {}

    out_path = ensure_dir(out_dir)
    outputs: dict[str, Path] = {}

    payload = {}
    for step, stats in correlations.items():
        for key, value in stats.items():
            payload[f"{key}_{step}"] = value
    correlation_npz = out_path / f"{output_prefix}_two_point_correlations.npz"
    np.savez_compressed(correlation_npz, allow_pickle=False, **payload)
    outputs["two_point_correlations_npz"] = correlation_npz

    if backend is not None:
        outputs["two_point_correlations_figure"] = _save_figure(
            backend,
            correlations_figure(correlations),
            out_path,
            f"{output_prefix}_two_point_correlations",
        )
    return outputs


def write_two_dimensional_cascade_outputs(
    out_dir: PathLike,
    cascade_spectra: dict[int, dict[str, np.ndarray]],
    *,
    output_prefix: str = "flow",
    energy_slope_guide: PowerLawGuide | None = None,
    enstrophy_slope_guide: PowerLawGuide | None = None,
    backend: Backend | None = None,
) -> dict[str, Path]:
    """
    Write the 2D cascade spectra and, given a backend, their figure.

    The NPZ file holds each spectrum of each slot as ``<name>_<step>``. An empty
    ``cascade_spectra`` writes nothing.

    Args:
        out_dir: The output directory. The function creates it.
        cascade_spectra: The spectra of each slot, from
            ``analyze_rollout_two_dimensional_cascade_spectra``.
        output_prefix: The prefix of every file name.
        energy_slope_guide: The power-law guide over the energy spectrum. ``None`` draws
            none.
        enstrophy_slope_guide: The power-law guide over the enstrophy spectrum. ``None``
            draws none.
        backend: The figure backend. ``None`` writes no figure.

    Returns:
        The path of each file, keyed ``two_dimensional_cascade_spectra_npz`` and, with a
        backend, ``two_dimensional_cascade_spectra_figure``. The dict is empty when
        ``cascade_spectra`` is empty.
    """
    if not cascade_spectra:
        return {}

    out_path = ensure_dir(out_dir)
    outputs: dict[str, Path] = {}

    payload = {}
    for step, spectra in cascade_spectra.items():
        for key, value in spectra.items():
            payload[f"{key}_{step}"] = value
    spectra_npz = out_path / f"{output_prefix}_2d_cascade_spectra.npz"
    np.savez_compressed(spectra_npz, allow_pickle=False, **payload)
    outputs["two_dimensional_cascade_spectra_npz"] = spectra_npz

    if backend is not None:
        outputs["two_dimensional_cascade_spectra_figure"] = _save_figure(
            backend,
            cascade_spectra_figure(
                cascade_spectra,
                energy_guide=energy_slope_guide,
                enstrophy_guide=enstrophy_slope_guide,
            ),
            out_path,
            f"{output_prefix}_2d_cascade_spectra",
        )
    return outputs


def write_flow_energy_spectrum_outputs(
    out_dir: PathLike,
    energy_spectra: dict[int, dict[str, np.ndarray]],
    *,
    output_prefix: str = "flow",
    spectrum_family: str = "three_dimensional_energy",
    energy_slope_guide: PowerLawGuide | None = None,
    backend: Backend | None = None,
) -> dict[str, Path]:
    """
    Write the hydrodynamic 3D or MHD energy spectra and, given a backend, their figure.

    The NPZ file holds each spectrum of each slot as ``<name>_<step>``. An empty
    ``energy_spectra`` writes nothing.

    Args:
        out_dir: The output directory. The function creates it.
        energy_spectra: The spectra of each slot, from
            ``analyze_rollout_inertial_spectra``.
        output_prefix: The prefix of every file name.
        spectrum_family: ``three_dimensional_energy`` or ``mhd_energy``. It names the
            files and sets the figure title.
        energy_slope_guide: The power-law guide over the energy spectrum. ``None`` draws
            none.
        backend: The figure backend. ``None`` writes no figure.

    Returns:
        The path of each file, keyed ``flow_energy_spectra_npz`` and, with a backend,
        ``flow_energy_spectra_figure``. The dict is empty when ``energy_spectra`` is
        empty.
    """
    if not energy_spectra:
        return {}

    out_path = ensure_dir(out_dir)
    outputs: dict[str, Path] = {}

    payload = {}
    for step, spectra in energy_spectra.items():
        for key, value in spectra.items():
            payload[f"{key}_{step}"] = value
    spectra_npz = out_path / f"{output_prefix}_{spectrum_family}_spectra.npz"
    np.savez_compressed(spectra_npz, allow_pickle=False, **payload)
    outputs["flow_energy_spectra_npz"] = spectra_npz

    if backend is not None:
        outputs["flow_energy_spectra_figure"] = _save_figure(
            backend,
            energy_spectra_figure(
                energy_spectra,
                spectrum_family=spectrum_family,
                energy_guide=energy_slope_guide,
            ),
            out_path,
            f"{output_prefix}_{spectrum_family}_spectra",
        )
    return outputs


def write_inertial_spectrum_outputs(
    out_dir: PathLike,
    spectrum_family: str,
    spectra: dict[int, dict[str, np.ndarray]],
    *,
    output_prefix: str = "flow",
    energy_slope_guide: PowerLawGuide | None = None,
    enstrophy_slope_guide: PowerLawGuide | None = None,
    backend: Backend | None = None,
) -> dict[str, Path]:
    """
    Write the spectra that ``analyze_rollout_inertial_spectra`` selects.

    The 2D cascade family goes to ``write_two_dimensional_cascade_outputs``. Any other
    family goes to ``write_flow_energy_spectrum_outputs``, with a ``k^(-5/3)`` guide
    when ``energy_slope_guide`` is ``None``.

    Args:
        out_dir: The output directory. The function creates it.
        spectrum_family: The family that ``analyze_rollout_inertial_spectra`` returns.
        spectra: The spectra of each slot, from ``analyze_rollout_inertial_spectra``.
        output_prefix: The prefix of every file name.
        energy_slope_guide: The power-law guide over the energy spectrum.
        enstrophy_slope_guide: The power-law guide over the enstrophy spectrum. Only the
            2D cascade family draws it.
        backend: The figure backend. ``None`` writes no figure.

    Returns:
        The paths that the chosen writer returns.
    """
    if spectrum_family == "two_dimensional_cascade":
        return write_two_dimensional_cascade_outputs(
            out_dir,
            spectra,
            output_prefix=output_prefix,
            energy_slope_guide=energy_slope_guide,
            enstrophy_slope_guide=enstrophy_slope_guide,
            backend=backend,
        )

    if energy_slope_guide is None:
        energy_slope_guide = PowerLawGuide(
            slope=-5.0 / 3.0, label=r"$k^{-5/3}$", vertical_offset=0.55
        )
    return write_flow_energy_spectrum_outputs(
        out_dir,
        spectra,
        output_prefix=output_prefix,
        spectrum_family=spectrum_family,
        energy_slope_guide=energy_slope_guide,
        backend=backend,
    )

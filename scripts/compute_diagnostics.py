# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Compute scalar diagnostics on paired neurde forecast result files.

The script reads files that a forecast eval writes with ``layout_profile=paired``. Each
field is ``observables/<var>/{pred,target}`` with a shared ``time/time_index``. The
script embeds a ``diagnostics/`` group into the same file with
:func:`neurde.io.rollout.write.write_forecast_diagnostics`. A second run overwrites the
diagnostics of the first. The backends differ:

* **HDF5** (``.h5`` and ``.hdf5``): the script replaces the ``diagnostics/`` group in
  append mode.
* **ADIOS2** (``.bp``): the script rewrites the whole file, because BP is not mutable in
  place for this layout. Configure ``forecast.diagnostics`` at eval time instead, so
  that the fields and the diagnostics share one write session.

Usage::

    python3 scripts/compute_diagnostics.py path/to/forecast_t0-0.h5 [more ...]
    python3 scripts/compute_diagnostics.py path/to/forecast_t0-0.bp

Edit the ``DIAGNOSTICS`` list below to choose the diagnostics. The script checks the
names against ``neurde.diagnostics.DIAGNOSTIC_NAMES`` at run time. An unknown name stops
the script with the list of valid names. The script computes no viscous diagnostic (a
dissipation rate or an effective viscosity): ``DIAGNOSTIC_NAMES`` has none, because
``compute_for_snapshot`` takes the velocity, the density and the grid, and no viscosity.
A viscous name stops the script as an unknown one.

The script is a separate file because it post-processes a forecast file after the eval
has ended. ``docs/utils/diagnostics.qmd`` gives its command. It calls the package and
no module of the package calls it.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from neurde.diagnostics import (
    compute_for_snapshot,
    validate_diagnostic_names,
)
from neurde.io.rollout.read.paired import PairedRolloutMeta, PairedRolloutReader
from neurde.io.rollout.write import write_forecast_diagnostics

# ---- EDIT THIS LIST TO ADD/REMOVE DIAGNOSTICS ----------------------------- #
DIAGNOSTICS: list[str] = [
    "kinetic_energy",
    "enstrophy",
    "palinstrophy",
    "divergence_vorticity_ratio",
    "density_rms_fluctuation",
    "speed_max",
]
# --------------------------------------------------------------------------- #


def _non_periodic_axes(
    meta: PairedRolloutMeta, override: list[int] | None
) -> tuple[int, ...]:
    """
    Return ``override``, else the axes that the file's boundary conditions do not wrap.

    Args:
        meta: The metadata of the paired file.
        override: The axes from the command line, or None.

    Returns:
        The 0-based axes to difference.

    Raises:
        SystemExit: If the file records no boundary conditions and ``override`` is None.
    """
    if override is not None:
        return tuple(override)
    if meta.boundary_conditions is None:
        raise SystemExit(
            f"{meta.path} records no boundary conditions: name the axes it is not "
            "periodic along with --non-periodic-axes (none: pass the flag alone)"
        )
    return meta.boundary_conditions.non_periodic_axes(meta.dimension or 0)


def _spacing_from_meta(reader: PairedRolloutReader) -> float:
    """Return the file's spatial resolution, or 1.0 without a discretization."""
    meta = reader.meta()
    if meta.discretization is not None:
        return float(meta.discretization.spatial.resolution)
    return 1.0


def compute_for_file(
    path: Path, names: list[str], non_periodic_axes: list[int] | None = None
) -> None:
    """
    Compute the diagnostics of one paired forecast file and write them into it.

    For each recorded step and each side (``pred``, ``target``) the function reads the
    velocity, and the density when the file has it. A side without a velocity stays NaN.
    The grid spacing is the spatial resolution of the file, or 1 when the file records
    no discretization. The write replaces any earlier ``diagnostics/`` group. A file
    with no boundary conditions and no ``non_periodic_axes`` stops with ``SystemExit``.
    A density diagnostic on a file without density raises ``ValueError`` from
    ``compute_for_snapshot``.

    Args:
        path: The paired forecast file (``.h5`` or ``.bp``). The function modifies it in
            place.
        names: The diagnostics to compute, each a member of ``DIAGNOSTIC_NAMES``.
        non_periodic_axes: The 0-based spatial axes that the flow does not wrap. None
            reads them from the boundary conditions of the file. An empty list means
            every axis wraps.
    """
    with PairedRolloutReader.open(path) as reader:
        meta = reader.meta()
        axes = _non_periodic_axes(meta, non_periodic_axes)
        steps = list(meta.record_steps)
        spacing = _spacing_from_meta(reader)
        n = len(steps)
        out: dict[str, dict[str, np.ndarray]] = {
            name: {
                "pred": np.full((n,), np.nan, dtype=np.float64),
                "target": np.full((n,), np.nan, dtype=np.float64),
            }
            for name in names
        }

        for idx in range(n):
            for side in ("pred", "target"):
                if not reader.has("velocity", side=side):
                    continue
                velocity = reader.read_at(
                    "velocity", idx, side=side, channel=slice(None)
                )
                density = None
                if reader.has("density", side=side):
                    density = reader.read_at("density", idx, side=side)
                stats = compute_for_snapshot(
                    velocity, density, names, spacing=spacing, non_periodic_axes=axes
                )
                for name, value in stats.items():
                    out[name][side][idx] = value

    write_forecast_diagnostics(path, diagnostics=out, all_record_steps=steps)
    print(
        f"[diagnostics] wrote {len(names)} diagnostic(s) for {len(steps)} step(s) "
        f"into {path}: {names}"
    )


def main(argv: list[str] | None = None) -> int:
    """
    Parse the command line and compute the diagnostics of each file.

    Args:
        argv: The command-line arguments. None reads ``sys.argv``.

    Returns:
        The exit status, always 0.
    """
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument(
        "paths",
        nargs="+",
        type=Path,
        help="Paired forecast files (.h5 / .bp) to process in place",
    )
    ap.add_argument(
        "--non-periodic-axes",
        nargs="*",
        type=int,
        default=None,
        help=(
            "Spatial axes the flow is not periodic along (differenced, not "
            "Fourier-transformed); default: read from the file's boundary conditions"
        ),
    )
    args = ap.parse_args(argv)

    names = validate_diagnostic_names(DIAGNOSTICS)

    for path in args.paths:
        compute_for_file(path, names=names, non_periodic_axes=args.non_periodic_axes)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

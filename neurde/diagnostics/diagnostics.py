# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Dispatch of the diagnostics that a config names by string.

The eval config lists diagnostic names, such as ``kinetic_energy`` or ``enstrophy``, in
``forecast.diagnostics``. This file computes only the named ones over saved forecast
snapshots and returns one series per name. The ones built from velocity gradients
(``GRADIENT_DIAGNOSTICS``) differentiate spectrally along the periodic axes of the case.
They difference along the others (``non_periodic_axes``). The other diagnostics are
pointwise and hold on any domain.

The file is separate from ``neurde.diagnostics.periodic`` because that package holds
solver-independent numerics, and this file binds their names to the eval config.
``neurde.evaluation.eval_context`` and ``scripts/compute_diagnostics.py`` import it
through ``neurde.diagnostics``, which only re-exports it.

``DIAGNOSTIC_NAMES`` is the single source of truth. A new diagnostic is one entry there
and one key of ``snapshot_diagnostics``, with no change to the config schema. Names in
the eval ``forecast.diagnostics`` are checked against it at run time. An unknown name
fails at once with the list of valid names.

This file does not persist the results. The eval embeds them with
:func:`neurde.io.rollout.write.write_paired_forecast_file`, in the same write session as
the paired fields, or later with
:func:`neurde.io.rollout.write.write_forecast_diagnostics`. See
``docs/utils/diagnostics.qmd`` for the on-disk layout and the ADIOS2 rewrite semantics.
"""

from __future__ import annotations

from collections.abc import Collection, Iterable, Mapping

import numpy as np

from neurde.diagnostics.periodic.numerics import (
    FieldArray,
    field_statistics,
    gradient_statistics,
    kinetic_energy,
    velocity_tensor,
)

__all__ = [
    "DIAGNOSTIC_NAMES",
    "compute_for_snapshot",
    "compute_for_forecast",
    "validate_diagnostic_names",
]


# The scalar diagnostics that ``forecast.diagnostics`` of an eval may name. A density
# diagnostic needs the density of the snapshot. A gradient diagnostic needs the
# derivatives of its velocity.
DIAGNOSTIC_NAMES: tuple[str, ...] = (
    "kinetic_energy",
    "enstrophy",
    "palinstrophy",
    "divergence_vorticity_ratio",
    "speed_max",
    "density_rms_fluctuation",
)
DENSITY_DIAGNOSTICS: frozenset[str] = frozenset({"density_rms_fluctuation"})
GRADIENT_DIAGNOSTICS: frozenset[str] = frozenset(
    {"enstrophy", "palinstrophy", "divergence_vorticity_ratio"}
)


def validate_diagnostic_names(names: Iterable[str]) -> list[str]:
    """
    Return the names as a list after checking each against ``DIAGNOSTIC_NAMES``.

    The check runs here, at run time, and not in the Pydantic config. The config schema
    therefore does not depend on the names.

    Args:
        names: Diagnostic names to check.

    Returns:
        The names, in the order given.

    Raises:
        ValueError: If a name is not in ``DIAGNOSTIC_NAMES``. The message lists the
            known names and names the first unknown one.
    """
    names = list(names)
    for name in names:
        if name not in DIAGNOSTIC_NAMES:
            raise ValueError(
                f"Unknown diagnostic '{name}'. Known: {sorted(DIAGNOSTIC_NAMES)}"
            )
    return names


def compute_for_snapshot(
    velocity: FieldArray,
    density: FieldArray | None,
    names: Iterable[str],
    *,
    spacing: float | Iterable[float] = 1.0,
    non_periodic_axes: Collection[int] = (),
) -> dict[str, float]:
    """
    Run the named diagnostics on one snapshot.

    A snapshot is one batch element at one time step. An unknown name raises
    ``ValueError`` through ``validate_diagnostic_names``.

    Args:
        velocity: Velocity, shape ``(D, *grid)`` or ``(1, D, *grid)``, with D 2 or 3.
        density: Density, shape ``(*grid)``, ``(1, *grid)`` or ``(1, 1, *grid)``.
            ``None`` is valid unless a diagnostic of ``DENSITY_DIAGNOSTICS`` is named.
        names: The diagnostics to compute, each a member of ``DIAGNOSTIC_NAMES``.
        spacing: Grid spacing of the derivatives, in lattice units. One value for every
            axis or one value for each axis.
        non_periodic_axes: The spatial axes along which the case is not periodic. The
            derivative along them is a finite difference and not spectral
            (:mod:`neurde.utils.derivatives`).

    Returns:
        The value of each named diagnostic, keyed by name, in the order of ``names``.

    Raises:
        ValueError: If ``density`` is ``None`` and a name needs the density.
    """
    names = validate_diagnostic_names(names)
    if density is None and (missing := DENSITY_DIAGNOSTICS.intersection(names)):
        raise ValueError(f"{sorted(missing)} need the density of the snapshot")
    velocity_t = velocity_tensor(velocity)
    stats: dict[str, float] = {}
    if "kinetic_energy" in names:
        stats["kinetic_energy"] = kinetic_energy(velocity_t)
    if "speed_max" in names:
        stats["speed_max"] = velocity_t.square().sum(dim=0).sqrt().max().item()
    if density is not None and "density_rms_fluctuation" in names:
        stats.update(field_statistics(density, "density"))
    if GRADIENT_DIAGNOSTICS.intersection(names):
        stats.update(
            gradient_statistics(
                velocity_t, spacing=spacing, non_periodic_axes=non_periodic_axes
            )
        )
    return {name: stats[name] for name in names}


def _snapshot(
    observables: Mapping[str, FieldArray], time_index: int
) -> tuple[FieldArray, FieldArray | None]:
    """
    Return the velocity and the density of batch element 0 at one time index.

    Args:
        observables: Fields of shape ``(B, C, T, *grid)``, keyed by name. The density is
            optional.
        time_index: Index along the time axis ``T``.

    Returns:
        The velocity, and the density or ``None`` when ``observables`` has none.
    """
    density = observables.get("density")
    return (
        observables["velocity"][0, :, time_index],
        None if density is None else density[0, :, time_index],
    )


def compute_for_forecast(
    pred_observables: Mapping[str, FieldArray],
    targets: Mapping[int, Mapping[str, FieldArray]],
    all_record_steps: Iterable[int],
    names: Iterable[str],
    *,
    spacing: float | Iterable[float] = 1.0,
    non_periodic_axes: Collection[int] = (),
) -> dict[str, dict[str, np.ndarray]]:
    """
    Compute the named diagnostics over every saved forecast step.

    Only batch element 0 enters. The eval pipeline writes only batch 0. A batch-aware
    output needs a change in the loop of this function and nowhere else.

    Args:
        pred_observables: Predicted fields keyed by name (``velocity`` and optionally
            ``density``), shape ``(B, C, T, *grid)``, with one time index for each entry
            of ``all_record_steps``.
        targets: Target fields by record step. Each entry maps a field name to an array
            of shape ``(B, C, 1, *grid)``. A step with no entry has no target.
        all_record_steps: The saved steps, in the order of the time axis of
            ``pred_observables``.
        names: The diagnostics to compute, each a member of ``DIAGNOSTIC_NAMES``.
        spacing: Grid spacing of the derivatives, in lattice units. One value for every
            axis or one value for each axis.
        non_periodic_axes: The spatial axes along which the case is not periodic. The
            derivative along them is a finite difference and not spectral.

    Returns:
        A dict ``{name: {"pred": array, "target": array}}``. Each array is float64 with
        one entry for each record step. A ``target`` entry is NaN at a step with no
        target.
    """
    names = validate_diagnostic_names(names)
    steps = list(all_record_steps)
    n = len(steps)

    out: dict[str, dict[str, np.ndarray]] = {
        name: {
            "pred": np.full((n,), np.nan, dtype=np.float64),
            "target": np.full((n,), np.nan, dtype=np.float64),
        }
        for name in names
    }

    for idx, step in enumerate(steps):
        # A target step is ``[B, C, T=1, *grid]``: time 0.
        sides = [("pred", pred_observables, idx)]
        if step in targets:
            sides.append(("target", targets[step], 0))
        for side, observables, time_index in sides:
            velocity, density = _snapshot(observables, time_index)
            stats = compute_for_snapshot(
                velocity,
                density,
                names,
                spacing=spacing,
                non_periodic_axes=non_periodic_axes,
            )
            for name, value in stats.items():
                out[name][side][idx] = value

    return out

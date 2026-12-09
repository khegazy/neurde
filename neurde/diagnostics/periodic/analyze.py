# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Analysis of grouped simulate rollouts with the periodic-flow diagnostics.

``run.py`` calls these functions. The file is separate from ``numerics`` because it
opens the rollout reader, picks the recorded steps and resolves the grid spacing. The
numerics see only arrays.
"""

from __future__ import annotations

import warnings
from collections.abc import Iterable
from pathlib import Path

import numpy as np

from neurde.config.common.rollout_backends import RolloutBackendOrAuto
from neurde.diagnostics.periodic.numerics import (
    append_balance_statistics,
    flow_energy_spectra,
    inertial_range_statistics,
    infer_spectrum_family,
    shell_energy_spectrum,
    snapshot_diagnostics,
    two_dimensional_cascade_spectra,
    two_point_correlation,
)
from neurde.io.rollout.read.grouped import GroupedRolloutMeta, GroupedRolloutReader


def spacing_from_meta(
    meta: GroupedRolloutMeta,
    spacing: float | Iterable[float] | None = None,
) -> float | list[float]:
    """
    Resolve the grid spacing of the spectral derivatives.

    An explicit ``spacing`` wins. Otherwise the function takes
    ``discretization.spatial.resolution`` from the rollout file when it is present, and
    1.0 (lattice units) when it is not.

    Args:
        meta: The metadata of the rollout.
        spacing: Explicit spacing, one value or one value for each axis. ``None`` takes
            the spacing from ``meta``.

    Returns:
        A float, or a list with one spacing for each axis.
    """
    if spacing is not None:
        if isinstance(spacing, (int, float)):
            return spacing
        return list(spacing)
    resolution = meta.discretization.spatial.resolution
    if resolution is not None:
        return resolution
    return 1.0


def sample_time_indices(recorded: np.ndarray, sample_every: int) -> list[int]:
    """
    Pick every ``sample_every``-th recorded slot and the last one.

    Args:
        recorded: The recorded slots of the rollout, ascending.
        sample_every: Stride in recorded slots. Must be positive.

    Returns:
        The sampled slots, ascending. The last recorded slot ends the list.

    Raises:
        ValueError: If ``sample_every`` is not positive or the rollout has no recorded
            slot.
    """
    if sample_every <= 0:
        raise ValueError("sample_every must be positive")
    if recorded.size == 0:
        raise ValueError("rollout has no saved time steps")
    steps = recorded[::sample_every].tolist()
    if steps[-1] != recorded[-1]:
        steps.append(int(recorded[-1]))
    return steps


def validate_time_index(step: int, recorded: np.ndarray, *, label: str) -> int:
    """
    Check that the rollout recorded a frame at ``step`` and return ``step``.

    Args:
        step: The requested slot.
        recorded: The recorded slots of the rollout.
        label: The kind of request, such as ``spectrum``. It appears in the error
            message.

    Returns:
        ``step``, unchanged.

    Raises:
        ValueError: If ``step`` is not in ``recorded``.
    """
    if step not in recorded:
        raise ValueError(
            f"{label} step {step} is not a recorded slot of this rollout "
            f"(recorded {recorded.size} between {recorded[0]} and {recorded[-1]})"
        )
    return step


def analyze_rollout(
    path: Path,
    *,
    sim: int = 0,
    sample_every: int = 1,
    spectrum_steps: Iterable[int] | None = None,
    viscosity: float | None = None,
    spacing: float | Iterable[float] | None = None,
    time_step: float = 1.0,
    backend: RolloutBackendOrAuto = "auto",
) -> tuple[dict[str, np.ndarray], dict[int, tuple[np.ndarray, np.ndarray]]]:
    """
    Compute time-series statistics and selected shell spectra of a rollout.

    The rollout has the grouped simulate layout: ``observables/velocity`` and an
    optional ``observables/density``. The reader opens HDF5 or ADIOS2 files. Turbulent
    Mach uses the rollout's stamped ``reference_sound_speed``. The time series holds
    every sampled slot, and the energy and enstrophy balance statistics are appended to
    it. A spectrum step that the rollout did not record raises ``ValueError``.

    Args:
        path: The rollout file.
        sim: The trajectory index in a multi-sim file.
        sample_every: Stride in recorded slots of the time series.
        spectrum_steps: The slots to compute shell spectra at. ``None`` takes the first
            and the last recorded slot.
        viscosity: Kinematic viscosity ``nu``. ``None`` leaves out the statistics that
            need it.
        spacing: Grid spacing of the derivatives. One value for every axis or one value
            for each axis. ``None`` takes it from the rollout.
        time_step: Time per step, used for the time derivatives of the balance
            statistics.
        backend: The rollout backend. ``auto`` lets the reader choose.

    Returns:
        A tuple ``(series, spectra)``. ``series`` maps each statistic name to a float64
        array with one entry for each sampled slot, and ``step`` holds the slots as
        int64. ``spectra`` maps each spectrum slot to ``(shells, energy)`` of
        ``shell_energy_spectrum``.

    Raises:
        KeyError: If the rollout has no ``observables/velocity``.
    """
    with GroupedRolloutReader.open(path, backend=backend) as reader:
        meta = reader.meta()
        if not meta.has("velocity", source="observables"):
            raise KeyError(
                f"{Path(path)} does not contain observables/velocity "
                f"(found: {list(meta.fields())})"
            )
        lattice_sound_speed = meta.require_reference_sound_speed()
        resolved_spacing = spacing_from_meta(meta, spacing)
        recorded = reader.recorded_slots(sim=sim)
        steps = sample_time_indices(recorded, sample_every)
        density_available = meta.has("density", source="observables")

        rows: list[dict[str, float]] = []
        for step in steps:
            velocity_step = reader.read_vector_slab("velocity", step, sim=sim)
            density_step = (
                reader.read_slab("density", step, sim=sim)
                if density_available
                else None
            )
            row = {"step": float(step)}
            row.update(
                snapshot_diagnostics(
                    velocity_step,
                    density=density_step,
                    lattice_sound_speed=lattice_sound_speed,
                    viscosity=viscosity,
                    spacing=resolved_spacing,
                )
            )
            rows.append(row)

        if spectrum_steps is None:
            spectrum_steps = [recorded[0], recorded[-1]]
        spectra = {}
        for step in spectrum_steps:
            step_int = validate_time_index(step, recorded, label="spectrum")
            velocity_step = reader.read_vector_slab("velocity", step_int, sim=sim)
            spectra[step_int] = shell_energy_spectrum(velocity_step)

    keys = sorted({key for row in rows for key in row})
    series: dict[str, np.ndarray] = {
        key: np.array([row.get(key, np.nan) for row in rows], dtype=np.float64)
        for key in keys
    }
    series["step"] = np.array(steps, dtype=np.int64)
    series = append_balance_statistics(series, viscosity=viscosity, time_step=time_step)
    return series, spectra


def analyze_rollout_two_dimensional_cascade_spectra(
    path: Path,
    *,
    sim: int = 0,
    spectrum_steps: Iterable[int] | None = None,
    spacing: float | Iterable[float] | None = None,
    energy_transfer_rate: float | None = None,
    enstrophy_transfer_rate: float | None = None,
    backend: RolloutBackendOrAuto = "auto",
) -> dict[int, dict[str, np.ndarray]]:
    """
    Compute the 2D cascade spectra of the rollout velocity when D=2.

    The function returns an empty dict for velocity data of any other dimension. A
    caller can then select it from the input dimension.

    Args:
        path: The rollout file.
        sim: The trajectory index in a multi-sim file.
        spectrum_steps: The slots to compute spectra at. ``None`` takes the first and
            the last recorded slot.
        spacing: Grid spacing of the derivatives. One value for every axis or one value
            for each axis. ``None`` takes it from the rollout.
        energy_transfer_rate: Upscale energy-transfer rate ``epsilon``, positive.
            ``None`` leaves out the compensated inverse-cascade spectrum.
        enstrophy_transfer_rate: Downscale enstrophy-transfer rate ``beta``, positive.
            ``None`` leaves out the compensated direct-cascade spectrum.
        backend: The rollout backend. ``auto`` lets the reader choose.

    Returns:
        The spectra of ``two_dimensional_cascade_spectra`` for each spectrum slot. The
        dict is empty when the velocity is not 2D.

    Raises:
        KeyError: If the rollout has no ``observables/velocity``.
    """
    with GroupedRolloutReader.open(path, backend=backend) as reader:
        meta = reader.meta()
        if not meta.has("velocity", source="observables"):
            raise KeyError(f"{Path(path)} does not contain observables/velocity")
        recorded = reader.recorded_slots(sim=sim)
        velocity0 = reader.read_vector_slab("velocity", int(recorded[0]), sim=sim)
        if velocity0.shape[0] != 2:
            return {}

        resolved_spacing = spacing_from_meta(meta, spacing)
        if spectrum_steps is None:
            spectrum_steps = [recorded[0], recorded[-1]]

        spectra: dict[int, dict[str, np.ndarray]] = {}
        for step in spectrum_steps:
            step_int = validate_time_index(step, recorded, label="spectrum")
            velocity_step = reader.read_vector_slab("velocity", step_int, sim=sim)
            spectra[step_int] = two_dimensional_cascade_spectra(
                velocity_step,
                spacing=resolved_spacing,
                energy_transfer_rate=energy_transfer_rate,
                enstrophy_transfer_rate=enstrophy_transfer_rate,
            )
    return spectra


def analyze_rollout_inertial_spectra(
    path: Path,
    *,
    sim: int = 0,
    spectrum_steps: Iterable[int] | None = None,
    spacing: float | Iterable[float] | None = None,
    energy_transfer_rate: float | None = None,
    enstrophy_transfer_rate: float | None = None,
    backend: RolloutBackendOrAuto = "auto",
) -> tuple[str, dict[int, dict[str, np.ndarray]]]:
    """
    Compute the inertial-range spectra that suit the fields of a grouped rollout.

    The available fields select the spectrum family:

    - With ``magnetic_field`` present, the total MHD energy spectra.
    - For hydrodynamic D=2, the 2D dual-cascade spectra.
    - For hydrodynamic D=3, the 3D kinetic-energy spectra.

    Any other velocity dimension raises ``ValueError`` through
    ``infer_spectrum_family``.

    Args:
        path: The rollout file.
        sim: The trajectory index in a multi-sim file.
        spectrum_steps: The slots to compute spectra at. ``None`` takes the first and
            the last recorded slot.
        spacing: Grid spacing of the derivatives. One value for every axis or one value
            for each axis. ``None`` takes it from the rollout.
        energy_transfer_rate: Energy transfer rate ``epsilon``, positive. ``None``
            leaves out the compensated energy spectrum.
        enstrophy_transfer_rate: Downscale enstrophy-transfer rate ``beta``, positive.
            Only the 2D cascade family uses it, and the other families warn when it is
            set. ``None`` leaves out its compensated spectrum.
        backend: The rollout backend. ``auto`` lets the reader choose.

    Returns:
        A tuple ``(family, spectra)``. ``family`` is ``mhd_energy``,
        ``two_dimensional_cascade`` or ``three_dimensional_energy``. ``spectra`` maps
        each spectrum slot to the spectra of that family.

    Raises:
        KeyError: If the rollout has no ``observables/velocity``.

    Warns:
        UserWarning: If ``enstrophy_transfer_rate`` is set and the family is not the 2D
            cascade, which is the only one that uses it.
    """
    with GroupedRolloutReader.open(path, backend=backend) as reader:
        meta = reader.meta()
        if not meta.has("velocity", source="observables"):
            raise KeyError(f"{Path(path)} does not contain observables/velocity")
        recorded = reader.recorded_slots(sim=sim)
        velocity0 = reader.read_vector_slab("velocity", int(recorded[0]), sim=sim)
        dim = velocity0.shape[0]
        has_magnetic_field = meta.has("magnetic_field", source="observables")
        spectrum_family = infer_spectrum_family(
            dim,
            has_magnetic_field=has_magnetic_field,
        )
        if (
            enstrophy_transfer_rate is not None
            and spectrum_family != "two_dimensional_cascade"
        ):
            warnings.warn(
                f"enstrophy_transfer_rate={enstrophy_transfer_rate} is ignored: only the "
                f"two_dimensional_cascade family uses it, and this rollout gives "
                f"{spectrum_family}.",
                UserWarning,
                stacklevel=2,
            )
        resolved_spacing = spacing_from_meta(meta, spacing)

        if spectrum_steps is None:
            spectrum_steps = [recorded[0], recorded[-1]]

        spectra: dict[int, dict[str, np.ndarray]] = {}
        for step in spectrum_steps:
            step_int = validate_time_index(step, recorded, label="spectrum")
            velocity_step = reader.read_vector_slab("velocity", step_int, sim=sim)
            if spectrum_family == "two_dimensional_cascade":
                spectra[step_int] = two_dimensional_cascade_spectra(
                    velocity_step,
                    spacing=resolved_spacing,
                    energy_transfer_rate=energy_transfer_rate,
                    enstrophy_transfer_rate=enstrophy_transfer_rate,
                )
            else:
                magnetic_step = (
                    reader.read_vector_slab("magnetic_field", step_int, sim=sim)
                    if has_magnetic_field
                    else None
                )
                spectra[step_int] = flow_energy_spectra(
                    velocity_step,
                    magnetic_field=magnetic_step,
                    spacing=resolved_spacing,
                    energy_transfer_rate=energy_transfer_rate,
                )
    return spectrum_family, spectra


def analyze_rollout_two_point_correlations(
    path: Path,
    *,
    sim: int = 0,
    correlation_steps: Iterable[int],
    separations: Iterable[int] | None = None,
    max_separation: int | None = None,
    backend: RolloutBackendOrAuto = "auto",
) -> dict[int, dict[str, np.ndarray]]:
    """
    Compute the two-point velocity correlations of a grouped rollout.

    Args:
        path: The rollout file.
        sim: The trajectory index in a multi-sim file.
        correlation_steps: The slots to compute correlations at.
        separations: The shifts in cells. ``None`` uses ``0`` to ``max_separation``.
        max_separation: The largest shift in cells. ``None`` takes
            ``max(1, min(grid) // 4)``. ``separations`` overrides it.
        backend: The rollout backend. ``auto`` lets the reader choose.

    Returns:
        The result of ``two_point_correlation`` for each correlation slot.

    Raises:
        KeyError: If the rollout has no ``observables/velocity``.
    """
    with GroupedRolloutReader.open(path, backend=backend) as reader:
        meta = reader.meta()
        if not meta.has("velocity", source="observables"):
            raise KeyError(f"{Path(path)} does not contain observables/velocity")
        recorded = reader.recorded_slots(sim=sim)
        velocity0 = reader.read_vector_slab("velocity", int(recorded[0]), sim=sim)
        grid_shape = velocity0.shape[1:]
        if separations is None:
            if max_separation is None:
                max_separation = max(1, min(grid_shape) // 4)
            separations = range(0, int(max_separation) + 1)

        correlations: dict[int, dict[str, np.ndarray]] = {}
        for step in correlation_steps:
            step_int = validate_time_index(step, recorded, label="correlation")
            velocity_step = reader.read_vector_slab("velocity", step_int, sim=sim)
            correlations[step_int] = two_point_correlation(
                velocity_step,
                separations=separations,
            )
    return correlations


def analyze_rollout_structure_functions(
    path: Path,
    *,
    sim: int = 0,
    structure_steps: Iterable[int],
    separations: Iterable[int] | None = None,
    max_separation: int | None = None,
    orders: Iterable[int] = (2, 4),
    backend: RolloutBackendOrAuto = "auto",
) -> dict[int, dict[str, np.ndarray]]:
    """
    Compute the inertial-range structure-function statistics of a grouped rollout.

    Args:
        path: The rollout file.
        sim: The trajectory index in a multi-sim file.
        structure_steps: The slots to compute structure functions at.
        separations: The shifts in cells. ``None`` uses ``1`` to ``max_separation``.
        max_separation: The largest shift in cells. ``None`` takes
            ``max(1, min(grid) // 4)``. ``separations`` overrides it.
        orders: The orders ``p`` of the moments ``S_p``.
        backend: The rollout backend. ``auto`` lets the reader choose.

    Returns:
        The result of ``inertial_range_statistics`` for each structure slot.

    Raises:
        KeyError: If the rollout has no ``observables/velocity``.
    """
    with GroupedRolloutReader.open(path, backend=backend) as reader:
        meta = reader.meta()
        if not meta.has("velocity", source="observables"):
            raise KeyError(f"{Path(path)} does not contain observables/velocity")
        recorded = reader.recorded_slots(sim=sim)
        velocity0 = reader.read_vector_slab("velocity", int(recorded[0]), sim=sim)
        grid_shape = velocity0.shape[1:]
        if separations is None:
            if max_separation is None:
                max_separation = max(1, min(grid_shape) // 4)
            separations = range(1, int(max_separation) + 1)

        structures: dict[int, dict[str, np.ndarray]] = {}
        for step in structure_steps:
            step_int = validate_time_index(step, recorded, label="structure")
            velocity_step = reader.read_vector_slab("velocity", step_int, sim=sim)
            structures[step_int] = inertial_range_statistics(
                velocity_step, separations=separations, orders=orders
            )
    return structures

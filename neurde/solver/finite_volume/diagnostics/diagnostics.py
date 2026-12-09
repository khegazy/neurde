# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The stabilizer diagnostics of a finite-volume run and the log lines of a refused trial.

The file holds ``StabilizerDiagnostics``, which counts the face predictor-corrector
and snapshots the cell a refused trial failed in, and the formatters of that snapshot.

It is a separate file because the solver owns one ``StabilizerDiagnostics``, and the face
corrector, the time-stepping policy and ``StepMetrics`` all use it. The sections it holds
are in ``stats.py``. This file adds the facade and the log output around them.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from neurde.grid import SpatialGrid
from neurde.logging.log_tags import LogTag
from neurde.simulation.component_log import log_tagged_block
from neurde.solver.finite_volume.diagnostics.stats import StepFailureSnapshot
from neurde.utils.layout import SPATIAL_AXIS_NAMES

if TYPE_CHECKING:
    from neurde.fields import Fields
    from neurde.logging import NeurdeProcessLog

Tensor = torch.Tensor

# Cap reject-detail log lines per consecutive-failure streak.
_STEP_FAILURE_LOG_LIMIT = 8


@dataclass(frozen=True)
class _CellIndex:
    """A cell of a batched field: its batch member and its index along each axis."""

    batch: int
    spatial: tuple[int, ...]


def _spatial_index_from_flat(
    flat_idx: int | Tensor, spatial_shape: tuple[int, ...]
) -> tuple[int, ...]:
    return tuple(
        int(i.item())
        for i in torch.unravel_index(torch.as_tensor(flat_idx), spatial_shape)
    )


def _batch_and_spatial_index(flat_idx: Tensor, shape: tuple[int, ...]) -> _CellIndex:
    """Split the index of a cell in a ``(B, *spatial)`` array into batch and cell."""
    batch, *spatial = _spatial_index_from_flat(flat_idx, shape)
    return _CellIndex(batch=batch, spatial=tuple(spatial))


def _first_true_cell(mask: Tensor) -> _CellIndex:
    """Find the first flagged cell of a ``(B, C, *spatial)`` mask."""
    if mask.ndim < 3:
        raise ValueError(
            f"expected (B, C, *spatial) mask; got shape {tuple(mask.shape)}"
        )
    flagged = mask.any(dim=1)
    flat_idx = torch.nonzero(flagged.reshape(-1), as_tuple=False)[0, 0]
    return _batch_and_spatial_index(flat_idx, tuple(flagged.shape))


def _argmin_cell(values: Tensor) -> _CellIndex:
    """Find the smallest value of channel 0 of a ``(B, C, *spatial)`` field."""
    if values.ndim < 3:
        raise ValueError(
            f"expected (B, C, *spatial) field; got shape {tuple(values.shape)}"
        )
    flat_idx = torch.argmin(values[:, 0].reshape(-1))
    return _batch_and_spatial_index(flat_idx, (values.shape[0], *values.shape[2:]))


def _scalar_at_cell(field: Tensor, cell: _CellIndex) -> Tensor:
    return field[(cell.batch, 0, *cell.spatial)]


def _velocity_at_cell(velocity: Tensor, cell: _CellIndex) -> float | tuple[float, ...]:
    if velocity.ndim == len(cell.spatial) + 2:
        vec = velocity[(cell.batch, slice(None), *cell.spatial)]
        if vec.numel() == 1:
            return float(vec.item())
        return tuple(float(v.item()) for v in vec)
    return float(_scalar_at_cell(velocity, cell).item())


def _pops_nonfinite_at_cell(
    fields: Fields, cell: _CellIndex, dist_labels: tuple[str, ...]
) -> bool:
    dists = getattr(fields, "dists", None)
    if dists is None:
        return False
    for name in dist_labels:
        if name not in dists:
            continue
        pop = dists.tensor(name)
        values = pop[(cell.batch, ..., *cell.spatial)]
        if not bool(torch.isfinite(values).all().item()):
            return True
    return False


def _trial_reject_reason_tags(
    *,
    density: Tensor,
    temperature: Tensor,
    velocity_at_cell: float | tuple[float, ...],
    floor: float,
    pops_nonfinite: bool,
) -> list[str]:
    """Name the reasons of a refused trial, as ``bad_state_mask`` does."""
    from neurde.constants import (
        TRIAL_SINGULAR_DENSITY_OVERFLOW,
        TRIAL_SINGULAR_SPEED_OVERFLOW,
        TRIAL_SINGULAR_TEMP_OVERFLOW,
    )
    from neurde.utils.tensor import dtype_eps

    reason: list[str] = []
    rho = float(density.item())
    temp = float(temperature.item())
    if isinstance(velocity_at_cell, tuple):
        speed = float(sum(v * v for v in velocity_at_cell) ** 0.5)
        vel_nonfinite = any(not (v == v) for v in velocity_at_cell)  # NaN check
    else:
        speed = abs(velocity_at_cell)
        vel_nonfinite = velocity_at_cell != velocity_at_cell

    if rho != rho:
        reason.append("density=nan")
    elif rho <= 0:
        reason.append("density<=0")
    if temp != temp:
        reason.append("temperature=nan")
    elif temp <= 0:
        reason.append("temperature<=0")
    if vel_nonfinite:
        reason.append("velocity_nonfinite")

    if temp <= floor * (1.0 + 8.0 * dtype_eps(temperature)):
        reason.append("temperature_at_floor")
    if rho > TRIAL_SINGULAR_DENSITY_OVERFLOW:
        reason.append("density_overflow")
    if temp > TRIAL_SINGULAR_TEMP_OVERFLOW:
        reason.append("temperature_overflow")
    if speed > TRIAL_SINGULAR_SPEED_OVERFLOW:
        reason.append("speed_overflow")
    if pops_nonfinite:
        reason.append("populations_nonfinite")
    if not reason:
        reason.append("trial_reject_unclassified")
    return reason


def _cell_coords(
    grid: SpatialGrid,
    spatial_index: tuple[int, ...],
    *,
    device: torch.device,
    dtype: torch.dtype,
) -> dict[str, float]:
    """Map a cell index to its coordinates, by axis name."""
    if grid.D != len(spatial_index):
        return {}
    return {
        SPATIAL_AXIS_NAMES[axis]: grid.cell_centers(axis, device=device, dtype=dtype)[
            index
        ].item()
        for axis, index in enumerate(spatial_index)
    }


def _format_velocity(velocity: float | tuple[float, ...]) -> str:
    if isinstance(velocity, tuple):
        if len(velocity) == 1:
            return f"{velocity[0]:.6e}"
        return "(" + ", ".join(f"{v:.6e}" for v in velocity) + ")"
    return f"{velocity:.6e}"


_REJECT_DETAIL_LABELS = (
    "trial rejected",
    "cell",
    "observables",
    "domain",
    "step",
    "reason",
)
_REJECT_DETAIL_LABEL_WIDTH = max(len(label) for label in _REJECT_DETAIL_LABELS)


def _reject_detail_line(label: str, body: str) -> str:
    return f"{label:<{_REJECT_DETAIL_LABEL_WIDTH}}  {body}"


def _step_failure_reject_log_lines(
    info: StepFailureSnapshot,
    *,
    t: float,
    steps: int,
    fails: int,
) -> list[str]:
    """Format the reject detail lines, without the tag that the emitter adds."""
    reasons = info.reason.replace(",", ", ")
    lines = [
        _reject_detail_line(
            "trial rejected",
            f"fail #{fails}  accepted_step={steps}  t={t:.6e}",
        ),
        _reject_detail_line("cell", _format_spatial_cell(info)),
        _reject_detail_line(
            "observables",
            f"rho={info.density:.6e}  T={info.temperature:.6e}"
            f"  u={_format_velocity(info.velocity)}",
        ),
        _reject_detail_line(
            "domain",
            f"rho=[{info.density_min:.3e}, {info.density_max:.3e}]"
            f"  T=[{info.temperature_min:.3e}, {info.temperature_max:.3e}]",
        ),
        _reject_detail_line(
            "step",
            f"dt={info.dt:.6e}  cfl={info.cfl:.6e}",
        ),
        _reject_detail_line("reason", reasons),
    ]
    return lines


def _format_spatial_cell(info: StepFailureSnapshot) -> str:
    spatial_index = info.spatial_index
    coords = info.coords or {}
    parts: list[str] = [f"batch={info.batch_index}"]
    if len(spatial_index) == 1:
        parts.append(f"ix={spatial_index[0]}")
    elif len(spatial_index) == 2:
        ix, iy = spatial_index
        parts.extend((f"ix={ix}", f"iy={iy}"))
    else:
        parts.append("index=" + ",".join(str(v) for v in spatial_index))
    for axis in SPATIAL_AXIS_NAMES[: len(spatial_index)]:
        if axis in coords:
            parts.append(f"{axis}={coords[axis]:.6e}")
    return " ".join(parts)


@dataclass
class StabilizerDiagnostics:
    """
    Stabilizer telemetry with typed section dataclasses.

    The master switch is ``telemetry_enabled``, set from the YAML key
    ``stabilizer_telemetry``. When it is off, the failure snapshot and the reject log do
    nothing.

    Args:
        telemetry_enabled: Whether the record helpers count and capture.
        last_step_failure: The snapshot of the last refused trial. ``None`` before one.
    """

    telemetry_enabled: bool = False
    last_step_failure: StepFailureSnapshot | None = None

    # --- resets ---------------------------------------------------------------

    def reset_for_run(self, *, telemetry_enabled: bool = False) -> None:
        """
        Reset the failure snapshot for a new run.

        Args:
            telemetry_enabled: The master switch for the run.
        """
        self.telemetry_enabled = telemetry_enabled
        self.last_step_failure = None

    # --- step failure ---------------------------------------------------------

    def capture_step_failure_snapshot(
        self,
        *,
        fields: Fields,
        mass_observable: str,
        dist_labels: tuple[str, ...],
        bad_mask: Tensor,
        floor: float,
        grid: SpatialGrid,
        device: torch.device,
        dtype: torch.dtype,
        dt: float,
        cfl: float,
    ) -> None:
        """
        Store a snapshot of the cell that a refused trial failed in.

        The method does nothing when telemetry is off.

        The snapshot goes to ``last_step_failure``. The cell is the first cell of
        *bad_mask*, or the cell of lowest temperature when the mask is empty.

        Args:
            fields: The candidate carrier of the refused trial.
            mass_observable: The name of the mass observable in ``fields.observables``.
            dist_labels: The labels of the populations checked for non-finite values.
            bad_mask: A boolean mask of the invalid cells, ``(B, C, *spatial)``. It
                broadcasts against the mass observable.
            floor: The positivity floor of the temperature.
            grid: The grid of the level. It gives the cell coordinates.
            device: The device for the coordinates.
            dtype: The precision of the coordinates.
            dt: The step of the refused trial.
            cfl: The CFL number of the refused trial.
        """
        if not self.telemetry_enabled:
            return
        observables = fields.observables
        density = observables[mass_observable]
        temperature = observables["temperature"]
        velocity = observables["velocity"]
        # Prefer the live trial gate so singular-frame / overflow rejects
        # select the same cells that caused ``candidate_is_acceptable`` to fail.
        bad = bad_mask | torch.zeros_like(density, dtype=torch.bool)
        cell = _first_true_cell(bad) if bad.any() else _argmin_cell(temperature)
        spatial_index = cell.spatial
        rho_cell = _scalar_at_cell(density, cell)
        temp_cell = _scalar_at_cell(temperature, cell)
        velocity_at_cell = _velocity_at_cell(velocity, cell)
        reason = _trial_reject_reason_tags(
            density=rho_cell,
            temperature=temp_cell,
            velocity_at_cell=velocity_at_cell,
            floor=floor,
            pops_nonfinite=_pops_nonfinite_at_cell(fields, cell, dist_labels),
        )
        self.last_step_failure = StepFailureSnapshot(
            batch_index=cell.batch,
            spatial_index=spatial_index,
            coords=_cell_coords(grid, spatial_index, device=device, dtype=dtype),
            density=float(rho_cell.item()),
            temperature=float(temp_cell.item()),
            velocity=velocity_at_cell,
            dt=dt,
            cfl=cfl,
            density_min=float(density.min().item()),
            density_max=float(density.max().item()),
            temperature_min=float(temperature.min().item()),
            temperature_max=float(temperature.max().item()),
            reason=",".join(reason),
        )

    def emit_step_failure_reject_detail(
        self,
        *,
        logger: NeurdeProcessLog | None,
        t: float,
        steps: int,
        fails: int,
    ) -> None:
        """
        Log the detail of a refused trial from the last snapshot.

        The method logs nothing when telemetry is off, when there is no logger or snapshot,
        or when *fails* exceeds the limit of eight lines for a streak of failures.

        Args:
            logger: The process logger. ``None`` logs nothing.
            t: The simulation time of the report.
            steps: The number of accepted steps.
            fails: The index of the refused trial in the streak of failures.
        """
        if not self.telemetry_enabled or logger is None:
            return
        if fails > _STEP_FAILURE_LOG_LIMIT:
            return
        info = self.last_step_failure
        if info is None:
            return
        lines = _step_failure_reject_log_lines(
            info,
            t=t,
            steps=steps,
            fails=fails,
        )
        log_tagged_block(logger, LogTag.FINITE_VOLUME_REJECT, lines, warning=True)


__all__ = ["StabilizerDiagnostics"]

# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Named alarm monitors for runtime signalling, over the whole domain or a spatial region.

An :class:`Alarm` reduces one observable to one scalar at a set cadence.
:func:`evaluate_alarm` does the reduction, collectively under domain decomposition.

``signals.py`` imports :class:`Alarm`, and ``engine.py`` imports the build and evaluate
functions. This file is separate from ``regions.py`` and ``dd.py``. It holds the cadence
and the reduction, ``regions.py`` holds the region data, and ``dd.py`` holds the
collectives.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import torch
from torch import Tensor

from neurde.config.components.runtime_control import AlarmConfig, MaskMode, ReduceMode
from neurde.runtime.control.dd import (
    alarm_region_local_mask,
    reduce_alarm_sample,
    solver_decomposition,
)
from neurde.runtime.control.regions import AlarmRegion

if TYPE_CHECKING:
    from neurde.solver.base import BaseSolver


@dataclass
class Alarm:
    """
    One named scalar monitor.

    A bulk alarm omits ``region``. A spatial alarm references a named
    :class:`AlarmRegion` from ``runtime_control.alarm_regions``.

    Args:
        name: The alarm name, which signals reference.
        quantity: Name of the observable to reduce. ``pressure`` falls back to density
            times temperature when the observables hold no pressure.
        reduce: How the masked values reduce to one scalar.
        mask: ``fluid`` keeps the fluid cells only. ``all`` keeps every cell.
        every_n: The alarm evaluates on accepted steps that ``every_n`` divides.
        region: The region to reduce over, or ``None`` for the whole domain.
        enabled: Whether the alarm evaluates.
    """

    name: str
    quantity: str
    reduce: ReduceMode = "mean"
    mask: MaskMode = "fluid"
    every_n: int = 1
    region: AlarmRegion | None = None
    enabled: bool = True

    @property
    def type(self) -> str:
        """The type of the region, or ``bulk`` without one."""
        if self.region is None:
            return "bulk"
        return self.region.type


def build_alarm(
    name: str,
    cfg: AlarmConfig,
    *,
    regions: dict[str, AlarmRegion],
) -> Alarm:
    """
    Build the alarm that a validated ``alarms`` entry names.

    Args:
        name: The alarm name.
        cfg: The validated ``alarms`` entry.
        regions: The alarm regions, by name. The alarm takes the one that the entry
            names.

    Returns:
        The alarm, over its region.

    Raises:
        KeyError: If the entry names a region that does not exist.
        ValueError: If the entry type does not match its region, or ``rel_l2_delta`` has
            a region.
    """
    region: AlarmRegion | None = None
    if cfg.region is not None:
        if cfg.region not in regions:
            raise KeyError(
                f"alarm {name!r} references unknown alarm_region {cfg.region!r}"
            )
        region = regions[cfg.region]
        if cfg.type is not None and cfg.type not in ("region", region.type):
            raise ValueError(
                f"alarm {name!r} type={cfg.type!r} does not match "
                f"alarm_region {cfg.region!r} type={region.type!r}"
            )
    if cfg.reduce == "rel_l2_delta" and region is not None:
        raise ValueError(f"alarm {name!r}: rel_l2_delta is bulk-only")
    return Alarm(
        name=name,
        quantity=cfg.quantity,
        reduce=cfg.reduce,
        mask=cfg.mask,
        every_n=cfg.every_n,
        region=region,
        enabled=cfg.enabled,
    )


def _resolve_field(observables: Mapping[str, Any], quantity: str) -> Tensor:
    if quantity in observables:
        return observables[quantity]
    if quantity == "pressure":
        if "pressure" in observables:
            return observables["pressure"]
        if "density" in observables and "temperature" in observables:
            return observables["density"] * observables["temperature"]
    raise KeyError(
        f"alarm quantity {quantity!r} not in observables (keys={sorted(observables)!r})"
    )


def _fluid_mask(solver: BaseSolver, field: Tensor) -> Tensor | None:
    mask = solver.fluid_mask()
    if mask is None:
        return None
    m = mask.to(device=field.device, dtype=torch.bool)
    spatial = field.shape[2:]
    while m.ndim > len(spatial):
        m = m.squeeze(0)
    if tuple(m.shape) != tuple(spatial):
        if m.numel() == int(torch.tensor(spatial).prod().item()) and m.ndim == 1:
            m = m.reshape(spatial)
        else:
            try:
                m = torch.broadcast_to(m, spatial)
            except RuntimeError:
                return None
    return m


def _combine_masks(spatial: Tensor | None, fluid: Tensor | None) -> Tensor | None:
    if spatial is None and fluid is None:
        return None
    if spatial is None:
        return fluid
    if fluid is None:
        return spatial
    return spatial & fluid


def _broadcast_mask(field: Tensor, mask: Tensor) -> Tensor:
    m = mask
    while m.ndim < field.ndim - 2:
        m = m.unsqueeze(0)
    while m.ndim < field.ndim:
        m = m.unsqueeze(0)
    return torch.broadcast_to(m, field.shape)


def _masked_values(field: Tensor, mask: Tensor | None) -> Tensor:
    if mask is None:
        return field.reshape(-1)
    m = _broadcast_mask(field, mask)
    return field.reshape(-1)[m.reshape(-1)]


def evaluate_alarm(
    alarm: Alarm,
    solver: BaseSolver,
    observables: Mapping[str, Any] | None,
    *,
    accepted_step: int,
    snapshots: dict[str, Tensor],
) -> float | None:
    """
    Reduce an observable to the monitor scalar.

    The function returns ``None`` when this step must not update the signal hold state.
    That happens for a disabled alarm, a cadence miss, no observables, the first
    ``rel_l2_delta`` sample, and an empty global support. Under domain decomposition the
    reductions are collective over the global region and fluid mask. So every rank must
    call it on the same steps.

    Args:
        alarm: The alarm to evaluate.
        solver: The solver that supplies the fluid mask and the decomposition.
        observables: The observables of the step, by name. ``None`` skips the
            evaluation.
        accepted_step: The accepted step number.
        snapshots: The previous field of each ``rel_l2_delta`` alarm, by alarm name. The
            function stores the current field in it.

    Returns:
        The monitor scalar, or ``None`` as described above.

    Raises:
        ValueError: If a ``rel_l2_delta`` alarm has a region.
    """
    if not alarm.enabled:
        return None
    if accepted_step % alarm.every_n != 0:
        return None
    if observables is None:
        return None

    field = _resolve_field(observables, alarm.quantity)
    if not isinstance(field, Tensor):
        field = torch.as_tensor(field)

    dd = solver_decomposition(solver)

    if alarm.reduce == "rel_l2_delta":
        if alarm.region is not None:
            raise ValueError(f"alarm {alarm.name!r}: rel_l2_delta requires bulk")
        mask = _fluid_mask(solver, field) if alarm.mask == "fluid" else None
        cur = field.detach()
        prev = snapshots.get(alarm.name)
        snapshots[alarm.name] = cur.clone()
        if prev is None:
            # Still participate in collectives on later steps. The first sample is
            # a global no-op, and all ranks return None together.
            return None
        if mask is not None:
            bmask = _broadcast_mask(cur, mask)
            cur_m = torch.where(bmask, cur, torch.zeros_like(cur))
            prev_m = torch.where(bmask, prev, torch.zeros_like(prev))
        else:
            cur_m, prev_m = cur, prev
        diff = cur_m - prev_m
        ss_diff = float(torch.sum(diff * diff).item())
        ss_ref = float(torch.sum(prev_m * prev_m).item())
        return reduce_alarm_sample(
            mode="rel_l2_delta",
            local_sum=0.0,
            local_count=0.0,
            local_min=float("inf"),
            local_max=float("-inf"),
            local_ss_diff=ss_diff,
            local_ss_ref=ss_ref,
            domain_decomposition=dd,
        )

    spatial = None
    if alarm.region is not None:
        spatial = alarm_region_local_mask(alarm.region, solver, field)
    fluid = _fluid_mask(solver, field) if alarm.mask == "fluid" else None
    mask = _combine_masks(spatial, fluid)

    vals = _masked_values(field, mask)
    if vals.numel() == 0:
        local_sum = 0.0
        local_count = 0.0
        local_min = float("inf")
        local_max = float("-inf")
    else:
        local_sum = float(vals.sum().item())
        local_count = float(vals.numel())
        local_min = float(vals.min().item())
        local_max = float(vals.max().item())
        if alarm.reduce == "probe":
            # One cell contributes (the first masked entry). Other ranks count 0.
            local_sum = float(vals.reshape(-1)[0].item())
            local_count = 1.0

    return reduce_alarm_sample(
        mode=alarm.reduce,
        local_sum=local_sum,
        local_count=local_count,
        local_min=local_min,
        local_max=local_max,
        domain_decomposition=dd,
    )

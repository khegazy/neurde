# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The finite-volume solver's own working set for one step.

The file holds :class:`FiniteVolumeStepWork`, which owns the step's scratch and its step size. The
collide stages the collided and bar-plus populations, the advect stages the advected
populations, and the observables finalize consumes them. None of it is a result. The step
produces populations and observables, and this is the scaffolding that it used.

It is a separate file because it is a member of
:class:`~neurde.solver.finite_volume.solver.FiniteVolumeSolver` and not a partition of the carrier. It carries
no unit, because the step creates and consumes everything here inside one step, in the
solver's own frame. The solver, the time-stepping policy and the DUGKS face pass import it.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from dataclasses import fields as dataclass_fields
from typing import Any

import torch

from neurde.solver.finite_volume.step.step_scratch import StepScratch

Tensor = torch.Tensor

_SCRATCH_POPULATION_FIELDS = ("collided", "prepared", "advected", "grid_zeroth")
"""The scratch fields that are a population set, a mapping of label to tensor."""

_SCRATCH_TENSOR_FIELDS = (
    "old_velocity",
    "old_temperature",
    "grid_sf",
    "grid_sg",
    "grid_energy_source",
    "grid_acceleration",
    "grid_response",
    "grid_reference_velocity",
    "grid_added_time",
    "force_sf_n",
    "force_sg_n",
    "force_acceleration_n",
    "force_energy_n",
)
"""Every optional tensor on :class:`StepScratch`, in declaration order."""

_SCRATCH_PLAIN_FIELDS = (
    "grid_source_dt",
    "force_corrector_pending",
)
"""The non-tensor scratch fields a resume needs."""


@dataclass(slots=True)
class FiniteVolumeStepWork:
    """
    The collide, advect and finalize staging for one finite-volume trial.

    Args:
        scratch: The staged populations and sources of the trial. ``None`` until the step
            first needs it.
        dt: The step of this trial, a 0-d tensor on the carrier's device. The
            time-stepping policy sets it at the start of every trial. The restore of a
            refused trial does not need it, and a checkpoint does not write it.
    """

    scratch: StepScratch | None = None
    dt: Tensor | None = None

    def require_dt(self) -> Tensor:
        """
        Return the step of this trial. Only a trial has one.

        Returns:
            The step, a 0-d tensor.

        Raises:
            RuntimeError: If the time-stepping policy has not set the step.
        """
        if self.dt is None:
            raise RuntimeError(
                "no step size for this trial: the time-stepping policy sets work.dt in "
                "begin_trial, before any kernel reads it"
            )
        return self.dt

    def require_scratch(self) -> StepScratch:
        """
        Get the scratch of the step, and create it on first use.

        Returns:
            The scratch.
        """
        if self.scratch is None:
            self.scratch = StepScratch()
        return self.scratch

    def cleanup_scratch_if_empty(self) -> None:
        """Drop the scratch once the step has taken everything off it."""
        if self.scratch is not None and self.scratch.is_empty():
            self.scratch = None

    def checkpoint_state(self) -> dict[str, Any] | None:
        """
        Collect every scratch field.

        A mid-step resume then continues the step that it stopped in.

        The trapezoid corrector keeps ``S^n`` here between its two passes. Observables finalize
        needs ``old_temperature``. A partial payload therefore resumes a forced or thermal
        run into a state that it was never in.

        Returns:
            The scratch fields by name. ``None`` when there is no scratch.
        """
        scratch = self.scratch
        if scratch is None:
            return None
        out: dict[str, Any] = {}
        for name in (*_SCRATCH_TENSOR_FIELDS, *_SCRATCH_POPULATION_FIELDS):
            value = getattr(scratch, name)
            if value is not None:
                out[name] = dict(value) if name in _SCRATCH_POPULATION_FIELDS else value
        for name in _SCRATCH_PLAIN_FIELDS:
            out[name] = getattr(scratch, name)
        return out

    def load_checkpoint_state(self, raw: Mapping[str, Any]) -> None:
        """
        Restore the scratch from a checkpoint.

        Args:
            raw: The scratch fields that :meth:`checkpoint_state` returned. An empty
                mapping leaves no scratch.
        """
        if not raw:
            self.scratch = None
            return
        scratch = StepScratch()
        known = {f.name for f in dataclass_fields(StepScratch)}
        for key, value in raw.items():
            if key in known:
                setattr(scratch, key, value)
        self.scratch = scratch

    def localize_state(self, fn: Callable[[Tensor], Tensor]) -> None:
        """
        Slice the staged tensors to the sub-domain of this rank.

        Args:
            fn: The function that slices one tensor to the sub-domain.
        """
        scratch = self.scratch
        if scratch is None:
            return
        for name in _SCRATCH_TENSOR_FIELDS:
            value = getattr(scratch, name)
            if isinstance(value, Tensor):
                setattr(scratch, name, fn(value))
        for name in _SCRATCH_POPULATION_FIELDS:
            populations = getattr(scratch, name)
            if populations is not None:
                setattr(
                    scratch,
                    name,
                    {label: fn(tensor) for label, tensor in populations.items()},
                )

    def reset_state(self) -> None:
        """Drop the scratch and the step."""
        self.scratch = None
        self.dt = None


__all__ = ["FiniteVolumeStepWork"]

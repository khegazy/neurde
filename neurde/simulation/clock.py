# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The simulation clock and its helpers, which live on ``fields.observables``.

Every solver family and the accepted-step loop read one clock, so its entries and
helpers are one file here. The solvers, the loop, the stop rules and the telemetry
import it. The rule that ``time`` advances by ``dt`` is the same for every solver, so it
lives here and not in a solver.

The entries are all in the frame the carrier is in: lattice units for the length of a
rollout.

- ``time``: elapsed physical time, a 0-d tensor. It advances by ``dt`` per accepted
  step, for every solver. The ``dt`` of lattice Boltzmann is the temporal resolution in
  lattice units, so ``time`` is ``time_index * dt``. The ``dt`` of a finite-volume run
  is its CFL step, so ``time`` is their running sum.
- ``dt``: the step the next advance takes, a Python float.
- ``time_index``: accepted steps taken, a Python int.
- ``time_convection``: ``time`` in domain crossings. The kinetic solvers (LBM and the finite-volume solver)
  derive it with ``derive_time_channels`` where the physics has a convective reference.
  A surrogate carries the other three.

A rollout can start from a batch of samples whose clocks differ. The samples of a
training batch start wherever the data put them. Such a rollout carries ``time``,
``time_index`` and ``time_convection`` as ``(B,)`` tensors, one entry per sample. Every
advance moves them together, and ``dt`` is the one step they all take. Samples that
share a clock keep the scalars, so a run is the same whether it was batched or not.

Code that acts on the clock needs one value. Runtime-control tracks and a forcing law
driven by the step are such code. It calls :func:`step_of` or :func:`uniform_step`,
which refuse a clock that the samples do not share. Code that only reports the clock
reads :func:`time_of`, the latest. Logs and an end time are such code.

``time`` and ``dt`` carry the time dimension, so the recorder converts them once on the
way to disk. A reader in the case's units calls :func:`clock_in_case_units`.
"""

from __future__ import annotations

from collections.abc import MutableMapping
from typing import TYPE_CHECKING, Any

import torch

if TYPE_CHECKING:
    from neurde.solver.base import BaseSolver


def ensure_clock(
    observables: MutableMapping[str, Any],
    *,
    dt: float,
    dtype: torch.dtype,
    device: torch.device,
) -> int:
    """
    Give the carrier a clock at rollout entry, keeping whatever it already has.

    A resumed run arrives with ``time`` and ``time_index``, and a fresh one with
    neither. ``time`` is a 0-d tensor in the run's dtype however it arrived, so every
    advance adds to the same kind of value. The function always writes ``dt``, because
    ``dt`` is the step of this run and a previous run cannot say it.

    Args:
        observables: The carrier's observables. The function writes ``time``,
            ``time_index`` and ``dt`` into it.
        dt: The step of this run, in the units of the carrier.
        dtype: The precision of ``time``.
        device: The device of ``time``.

    Returns:
        The starting step index: the ``time_index`` the carrier had, or 0.
    """
    if "time_index" not in observables:
        observables["time_index"] = 0
    index = int(observables["time_index"])
    observables["time"] = torch.as_tensor(
        observables["time"] if "time" in observables else index * dt,
        dtype=dtype,
        device=device,
    )
    observables["dt"] = dt
    return index


def start_clock(
    observables: MutableMapping[str, Any],
    *,
    index: int | torch.Tensor,
    dt: float,
    dtype: torch.dtype,
    device: torch.device,
) -> None:
    """
    Set the clock to step ``index`` of a run whose step is ``dt``.

    For a fixed step, ``time`` is ``index * dt`` by definition, so the function rebuilds
    it and does not keep it. A resumed ``time`` has been through the case's units and
    back, and need not be that product to the last bit. An ``index`` tensor is one step
    per sample (see the module docstring).

    Args:
        observables: The carrier's observables. The function writes ``time``,
            ``time_index`` and ``dt`` into it.
        index: The step to start from, or a ``(B,)`` integer tensor with one step per
            sample.
        dt: The step of this run, in the units of the carrier.
        dtype: The precision of ``time``.
        device: The device of ``time`` and of an ``index`` tensor.
    """
    if isinstance(index, torch.Tensor):
        index = index.to(device=device)
        observables["time"] = index.to(dtype) * dt
    else:
        observables["time"] = torch.as_tensor(index * dt, dtype=dtype, device=device)
    observables["time_index"] = index
    observables["dt"] = dt


@torch.compiler.disable
def advance_clock(observables: MutableMapping[str, Any]) -> None:
    """
    Advance the clock by one accepted step.

    The step does ``time += dt`` and ``time_index += 1``. The function rebuilds ``time``
    and does not add to it in place. A snapshot that someone took of the previous value
    does not move.

    Args:
        observables: The carrier's observables, which hold ``time``, ``dt`` and
            ``time_index``.
    """
    observables["time"] = observables["time"] + observables["dt"]
    observables["time_index"] = observables["time_index"] + 1


def shared_step(steps: torch.Tensor) -> int | torch.Tensor:
    """
    Return the step that a batch of samples start from.

    The result is the step the samples share, as an int. If the samples differ, the
    result is one step per sample.

    Args:
        steps: The step of each sample, in any shape.

    Returns:
        An int when all samples share the step. Otherwise a flat integer tensor with one
        entry per sample.
    """
    flat = steps.reshape(-1).to(torch.long)
    return int(flat[0]) if bool((flat == flat[0]).all()) else flat


class UnsharedClockError(ValueError):
    """The error for samples whose clocks differ when a consumer acts on the clock."""


def uniform_step(index: int | torch.Tensor) -> int:
    """
    Return the one step a clock reads, for a consumer that acts on it.

    A scalar is its own value. Per-sample steps are one value only when the samples
    share it.

    Args:
        index: The ``time_index`` of the carrier: a scalar, or one step per sample.

    Returns:
        The step as an int.

    Raises:
        UnsharedClockError: If the per-sample steps differ.
    """
    if not isinstance(index, torch.Tensor):
        return int(index)
    steps = index.reshape(-1)
    if not bool((steps == steps[0]).all()):
        raise UnsharedClockError(
            "the samples of this batch are at different steps of the clock "
            f"({steps.tolist()}), and this run acts on the clock (runtime-control "
            "tracks, or a forcing law driven by the step); batch samples that share a "
            "step, or set launch.train_micro_batch_size=1 and launch.eval_batch_size=1"
        )
    return int(steps[0])


def step_of(observables: MutableMapping[str, Any]) -> int:
    """
    Return the accepted steps taken so far, for a consumer that acts on them.

    The function raises ``UnsharedClockError`` when the samples are at different steps
    (:func:`uniform_step`).

    Args:
        observables: The carrier's observables, which hold ``time_index``.

    Returns:
        The step as an int.
    """
    return uniform_step(observables["time_index"])


def latest(value: torch.Tensor | float) -> float:
    """
    Return a clock value as one float.

    The value of a per-sample clock is the latest entry, which is the largest.

    Args:
        value: A clock value: a scalar, or one entry per sample.

    Returns:
        The value as a float.
    """
    return float(value.max()) if isinstance(value, torch.Tensor) else float(value)


def time_of(observables: MutableMapping[str, Any]) -> float:
    """
    Return the elapsed time to report or to compare with an end time.

    The value of a per-sample clock is the latest sample's.

    Args:
        observables: The carrier's observables, which hold ``time``.

    Returns:
        The elapsed time as a float, in the units of the carrier.
    """
    return latest(observables["time"])


def clock_in_case_units(
    solver: BaseSolver, observables: MutableMapping[str, Any]
) -> tuple[float, float]:
    """
    Return ``(time, dt)`` in the units that the case was written in.

    A runtime-control track, an end time and a log line mean this time. The carrier
    holds the lattice value, and the solver converts it the way the recorder does.

    Args:
        solver: The solver that converts a carrier value into the case's units.
        observables: The carrier's observables, which hold ``time`` and ``dt``.

    Returns:
        The latest ``time`` and the ``dt``, both as floats in the case's units.
    """
    return (
        latest(solver.value_in_case_units("time", observables["time"])),
        float(solver.value_in_case_units("dt", observables["dt"])),
    )

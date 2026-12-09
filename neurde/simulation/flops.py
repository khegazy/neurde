# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Algorithmic FLOP counts of a simulation rollout, kept in the step statistics.

``add_simulation_flops`` notes the count of a module for one step. ``flop_log_dict``
turns the counts of a rollout into tracker scalars. ``FlopCount`` is the sample.

Collisions, equilibrium closures and other solver modules call ``add_simulation_flops``.
The file imports the statistics only for typing, so those modules can import it without
the statistics module. The formulas of the counts are in the ``flop_formulas`` package.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, ClassVar

from neurde.simulation.component_log import component_family
from neurde.simulation.metrics import MetricKinds, StepSample

if TYPE_CHECKING:
    from neurde.simulation.protocols import StatisticsOwner
    from neurde.simulation.statistics import SimulationStatistics

FLOPS_FAMILY = "flops"
"""
The family head of the statistics components that count FLOPs.

Each kind of work that a module counts has one component, ``flops.<work>``.
"""


@dataclass(frozen=True)
class FlopCount(StepSample):
    """
    What one module spent on one kind of work in one accepted step.

    Totals are forward-only, with no backward pass and no optimizer. Streaming, halo
    exchange and IO are excluded because they are memory-bound. The counts add over
    steps and over ranks.

    Args:
        flops: The floating-point operations of the module in the step.
    """

    flops: float

    kinds: ClassVar[MetricKinds] = MetricKinds(
        totals=frozenset({"flops"}), on_console=False
    )


def add_simulation_flops(owner: StatisticsOwner, work: str, flops: int) -> None:
    """
    Note the FLOPs of one kind of work for the statistics of an owner.

    The count waits in the bag (:attr:`SimulationStatistics.noted`) until the run half
    settles it once for each step. So the function is plain Python that
    ``torch.compile`` traces into the step. Recording at the call would mutate counters
    that the graph is guarded on, and the step would recompile each time. A call that
    compile skips (``torch.compiler.disable``) would split the step into one graph for
    each call. The function does nothing when the owner has no rollout statistics or
    ``flops`` is not positive.

    Args:
        owner: The object that holds ``simulation_statistics``, which can be ``None``.
        work: The kind of work, such as ``collision/F/kbc``.
        flops: The floating-point operations of the work, forward only.
    """
    stats = owner.simulation_statistics
    if stats is None or flops <= 0:
        return
    stats.noted.append((f"{FLOPS_FAMILY}.{work}", FlopCount(flops)))


def flop_log_dict(
    stats: SimulationStatistics | None, steps: int, prefix: str = "flops"
) -> dict[str, float]:
    """
    Return the FLOPs of a statistics object as tracker scalars.

    Args:
        stats: The simulation statistics. ``None`` gives a total of zero.
        steps: The number of accepted steps that the counts cover.
        prefix: The prefix of every key.

    Returns:
        A dict with ``<prefix>/cumulative`` (the total), ``<prefix>/steps_recorded``
        (``steps``) and ``<prefix>/components/<work>`` for each kind of work. The key
        ``<prefix>/per_accepted_step`` (the total over ``steps``) is present when
        ``steps`` is positive.
    """
    by_work = (
        {}
        if stats is None
        else {
            component.removeprefix(f"{FLOPS_FAMILY}."): summary["flops"]
            for component, summary in stats.to_summary_dict().items()
            if component_family(component) == FLOPS_FAMILY
        }
    )
    total = sum(by_work.values())
    metrics = {f"{prefix}/cumulative": total, f"{prefix}/steps_recorded": steps}
    if steps > 0:
        metrics[f"{prefix}/per_accepted_step"] = total / steps
    for work, flops in sorted(by_work.items()):
        metrics[f"{prefix}/components/{work}"] = flops
    return metrics


__all__ = ["FLOPS_FAMILY", "FlopCount", "add_simulation_flops", "flop_log_dict"]

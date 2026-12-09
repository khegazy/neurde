# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""`neurde/simulation/flops.py`: algorithmic FLOP counts, one statistics component per
kind of work, in the bag of the module that counts it."""

from __future__ import annotations

import pytest
from hypothesis import given
from neurde.simulation.access import kinetic_solver_of
from neurde.simulation.flops import FlopCount, add_simulation_flops, flop_log_dict
from neurde.simulation.protocols import StatisticsOwner
from neurde.simulation.statistics import SimulationStatistics
from tests.support.solvers import fresh_solver_for
from tests.support.strategies import flop_amounts, step_counts

CASE = ("testing/minimal", "case.discretization.spatial.grid=[4,4]")
ENTRIES = flop_amounts()


class Owner:
    def __init__(self) -> None:
        self.simulation_statistics: SimulationStatistics | None = SimulationStatistics()


@pytest.mark.property
@given(entries=ENTRIES, steps=step_counts(maximum=5))
def test_the_counts_sum_per_kind_of_work_and_per_step(
    entries: list[tuple[str, int]], steps: int
) -> None:
    owner = Owner()
    for key, amount in entries:
        add_simulation_flops(owner, key, amount)

    total = sum(max(amount, 0) for _, amount in entries)
    metrics = flop_log_dict(owner.simulation_statistics, steps)
    assert metrics["flops/cumulative"] == pytest.approx(total)
    assert metrics["flops/steps_recorded"] == steps
    assert metrics["flops/per_accepted_step"] == pytest.approx(total / steps)
    for key in {key for key, amount in entries if amount > 0}:
        assert metrics[f"flops/components/{key}"] == pytest.approx(
            sum(a for k, a in entries if k == key and a > 0)
        )


@pytest.mark.property
@given(left=ENTRIES, right=ENTRIES)
def test_the_counts_of_two_ranks_add(
    left: list[tuple[str, int]], right: list[tuple[str, int]]
) -> None:
    owners = (Owner(), Owner())
    for owner, entries in zip(owners, (left, right), strict=True):
        for key, amount in entries:
            add_simulation_flops(owner, key, amount)
    bags = [owner.simulation_statistics for owner in owners]
    assert all(bag is not None for bag in bags)

    run = SimulationStatistics.across_ranks([bag for bag in bags if bag is not None])

    expected = sum(max(a, 0) for _, a in left) + sum(max(a, 0) for _, a in right)
    assert flop_log_dict(run, 1)["flops/cumulative"] == pytest.approx(expected)


def test_a_module_without_statistics_counts_nothing() -> None:
    """A training run should not pay for recording it never reads."""
    owner = Owner()
    owner.simulation_statistics = None

    add_simulation_flops(owner, "collision/F/bgk", 10)

    assert owner.simulation_statistics is None
    assert flop_log_dict(None, 3)["flops/cumulative"] == 0


def test_a_count_waits_on_the_bag_until_it_is_read() -> None:
    """What the run half settles each step, and any reader settles when it asks, so that
    the call itself is plain Python that a compiled step can hold."""
    owner = Owner()
    assert owner.simulation_statistics is not None
    bag = owner.simulation_statistics

    add_simulation_flops(owner, "collision/F/bgk", 10)
    add_simulation_flops(owner, "collision/F/bgk", 5)

    assert bag.noted == [
        ("flops.collision/F/bgk", FlopCount(10)),
        ("flops.collision/F/bgk", FlopCount(5)),
    ]
    assert flop_log_dict(bag, 1)["flops/components/collision/F/bgk"] == 15
    assert bag.noted == []


def test_the_counts_stay_out_of_the_console() -> None:
    owner = Owner()
    add_simulation_flops(owner, "collision/F/bgk", 10)

    assert owner.simulation_statistics is not None
    assert owner.simulation_statistics.components() == ["flops.collision/F/bgk"]
    assert owner.simulation_statistics.components(console_only=True) == []


def test_each_module_counts_into_its_own_bag() -> None:
    """A shared bag made every total unattributable; each module keeps its own."""
    solver = kinetic_solver_of(fresh_solver_for(*CASE))
    owners = solver.statistics_owners()
    for owner in owners.values():
        owner.simulation_statistics = SimulationStatistics()

    collision, equilibrium = solver.collision, solver.equilibria["F"]
    assert isinstance(collision, StatisticsOwner)
    assert isinstance(equilibrium, StatisticsOwner)

    add_simulation_flops(collision, "collision/F/bgk", 12)
    add_simulation_flops(equilibrium, "equilibrium/F/poly", 30)

    def counted(name: str) -> float:
        bag = owners[name].simulation_statistics
        assert bag is not None
        return flop_log_dict(bag, 1)["flops/cumulative"]

    assert counted("collision") == 12
    assert counted("equilibrium/F") == 30
    assert counted("stabilizer") == 0

# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
A lattice Boltzmann case that omits a block it needs is refused, with the field, the
config key and the family in the message.

A case built in Python can leave out ``collision`` or ``equilibrium_closure``,
which a composed case gets from its presets. The solver refuses a missing collision when
it is built. The missing closures are a fact of the run, so the compose gate refuses them
(:func:`~neurde.runtime.run_checks.check_run_against_registries`). A run that skips compose
is not checked for them, and the solver refuses a run with none.
"""

from __future__ import annotations

from typing import Any

import neurde
import pytest
from neurde.api.boundaries import BoundaryConditions, PeriodicAxes
from neurde.api.closures import PolynomialClosure
from neurde.api.collisions import BGKCollision
from neurde.api.config import (
    DiscretizationConfig,
    LatticeConfig,
    SimulationConfig,
    SolverRunConfig,
    SpatialDiscretizationConfig,
    TemporalDiscretizationConfig,
)
from neurde.api.physics import (
    WeaklyCompressibleParameters,
    WeaklyCompressiblePhysicsConfig,
)
from neurde.api.runtime import NeurdeProcessLog, single_process_config
from neurde.api.solvers import LBMSolverConfig
from neurde.runtime.run_checks import check_run_against_registries


def omitting(**without: Any) -> SolverRunConfig:
    """The run of the case of the record-and-read walkthrough, with the given blocks set
    to the given values (``...`` drops a block)."""
    blocks: dict[str, Any] = {
        "collision": BGKCollision(),
        "equilibrium_closure": {"F": PolynomialClosure()},
    }
    blocks.update(without)
    case = SimulationConfig(
        id="required_blocks",
        group=None,
        units="lattice",
        discretization=DiscretizationConfig(
            spatial=SpatialDiscretizationConfig(grid=[8, 8], resolution=1),
            temporal=TemporalDiscretizationConfig(grid=2, resolution=1),
        ),
        physics=WeaklyCompressiblePhysicsConfig(
            parameters=WeaklyCompressibleParameters(reynolds=100.0, mach=0.1)
        ),
        lattice=LatticeConfig(type="D2Q9"),
        solver=LBMSolverConfig(),
        boundary_conditions=BoundaryConditions(Periodic=PeriodicAxes(axes=("x", "y"))),
        **{name: value for name, value in blocks.items() if value is not ...},
    )
    return SolverRunConfig(simulation=case)


def _build(**without: Any) -> object:
    """Build the solver of ``omitting(**without)``."""
    return neurde.build_solver(
        omitting(**without),
        logger=NeurdeProcessLog.null("required_blocks"),
        process_config=single_process_config(device="cpu"),
    )


def test_a_case_with_every_block_builds() -> None:
    assert _build() is not None


@pytest.mark.parametrize("value", [..., None])
def test_a_case_without_a_collision_names_the_field_and_the_key(value: Any) -> None:
    with pytest.raises(ValueError, match=r"collision.*`collision`.*type: BGK"):
        _build(collision=value)


@pytest.mark.parametrize("value", [..., None, {}])
def test_a_case_without_closures_names_the_field_the_key_and_the_populations(
    value: Any,
) -> None:
    with pytest.raises(ValueError) as refused:
        check_run_against_registries(omitting(equilibrium_closure=value))

    message = str(refused.value)
    assert "equilibrium_closure" in message
    assert "`equilibrium_closure`" in message
    assert "weakly_compressible_isothermal_fluids" in message
    assert "['F']" in message


def test_a_closure_for_another_population_does_not_stand_in_for_the_missing_one() -> (
    None
):
    with pytest.raises(ValueError, match=r"no equilibrium closure for the populations"):
        check_run_against_registries(
            omitting(equilibrium_closure={"G": PolynomialClosure()})
        )


def test_a_case_built_in_python_without_closures_is_refused_by_the_solver() -> None:
    with pytest.raises(ValueError, match=r"states no equilibrium closure"):
        _build(equilibrium_closure=...)

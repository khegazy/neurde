# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""`neurde/physics_schemes/base/parameters.py`: `complete_parameters` completing the
parameters a case authored into the ones a run is built from."""

from __future__ import annotations

import logging

import pytest
from neurde.config.common.discretization import resolve_discretization
from neurde.config.physics.compressible_fluids import CompressibleFluidsParameters
from neurde.logging import NeurdeProcessLog
from neurde.physics_schemes.base.parameters import obstacle_transverse_length
from pydantic import ValidationError
from tests.support.assertions import RTOL, present
from tests.support.cases import UNIT_VARIANTS, compose_case, parameters_of
from tests.support.contexts import complete_physics_parameters
from tests.support.obstacles import cylinder

LOG_NAME = "tests.physics_schemes.base.parameters"
FREESTREAM = {"mach": 0.1, "reynolds": 100.0}


@pytest.mark.parametrize(
    ("case", "overrides"),
    [
        ("flow_around_objects/cylinder", {}),
        (
            "testing/minimal_compressible",
            {"mach": 0.1, "reynolds": 100.0, "dynamic_viscosity": None},
        ),
    ],
)
def test_validating_completed_parameters_again_changes_nothing(
    case: str, overrides: dict[str, float | None]
) -> None:
    """
    The completion is a fixed point: running it on its own output leaves it be.

    A closure that re-derived, say, the viscosity from a length it had itself written
    would drift every time a context is rebuilt from completed parameters.
    """
    run_cfg = compose_case(case, UNIT_VARIANTS["lattice"])
    authored = parameters_of(run_cfg, CompressibleFluidsParameters).model_copy(
        update=overrides
    )
    once = complete_physics_parameters(
        run_cfg, authored, kind=CompressibleFluidsParameters
    )
    twice = complete_physics_parameters(
        run_cfg, once, kind=CompressibleFluidsParameters
    )
    assert twice == once


def test_cylinder_closes_the_freestream_from_its_diameter() -> None:
    """Ma, Re and the cylinder's radius give the reference length and the viscosity."""
    run_cfg = compose_case("flow_around_objects/cylinder", UNIT_VARIANTS["lattice"])

    closed = complete_physics_parameters(run_cfg, kind=CompressibleFluidsParameters)

    assert present(closed.reference).length == pytest.approx(40.0, rel=RTOL)
    assert closed.dynamic_viscosity is not None


def test_the_domain_length_is_the_last_resort() -> None:
    """No reference length, no obstacle, no viscosity: the domain closes Re."""
    run_cfg = compose_case("testing/minimal_compressible", UNIT_VARIANTS["lattice"])
    authored = parameters_of(run_cfg, CompressibleFluidsParameters).model_copy(
        update={**FREESTREAM, "dynamic_viscosity": None}
    )

    closed = complete_physics_parameters(
        run_cfg, authored, kind=CompressibleFluidsParameters
    )

    domain = present(
        resolve_discretization(run_cfg.simulation.discretization).spatial.length
    )[0]
    assert present(closed.reference).length == pytest.approx(domain, rel=RTOL)
    assert closed.kinematic_viscosity is not None


def test_an_authored_viscosity_is_not_replaced_by_the_domain_fallback() -> None:
    run_cfg = compose_case("testing/minimal_compressible", UNIT_VARIANTS["lattice"])
    authored = parameters_of(run_cfg, CompressibleFluidsParameters).model_copy(
        update=FREESTREAM
    )

    closed = complete_physics_parameters(
        run_cfg, authored, kind=CompressibleFluidsParameters
    )

    assert present(closed.reference).length is None
    assert closed.dynamic_viscosity == pytest.approx(0.025, rel=RTOL)


def test_a_missing_viscosity_is_named() -> None:
    run_cfg = compose_case("flow_around_objects/cylinder", UNIT_VARIANTS["lattice"])
    authored = parameters_of(run_cfg, CompressibleFluidsParameters).model_copy(
        update={"mach": None, "reynolds": None}
    )

    with pytest.raises(ValidationError, match="viscosity"):
        complete_physics_parameters(
            run_cfg, authored, kind=CompressibleFluidsParameters
        )


def test_the_domain_fallback_says_so(caplog: pytest.LogCaptureFixture) -> None:
    """The viscosity taken from the domain length is not a silent choice."""
    run_cfg = compose_case("testing/minimal_compressible", UNIT_VARIANTS["lattice"])
    authored = parameters_of(run_cfg, CompressibleFluidsParameters).model_copy(
        update={**FREESTREAM, "dynamic_viscosity": None}
    )

    with caplog.at_level(logging.INFO, logger=LOG_NAME):
        complete_physics_parameters(
            run_cfg,
            authored,
            logger=NeurdeProcessLog(LOG_NAME),
            kind=CompressibleFluidsParameters,
        )

    assert "domain length" in caplog.text


def test_the_reynolds_closure_says_which_length_it_used(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """``reference.length`` when the case states one, the domain's length without it."""
    run_cfg = compose_case("testing/minimal_compressible", UNIT_VARIANTS["lattice"])
    authored = parameters_of(run_cfg, CompressibleFluidsParameters).model_copy(
        update={**FREESTREAM, "dynamic_viscosity": None}
    )
    reference = present(authored.reference).model_copy(update={"length": 7.0})

    with caplog.at_level(logging.INFO, logger=LOG_NAME):
        complete_physics_parameters(
            run_cfg,
            authored.model_copy(update={"reference": reference}),
            logger=NeurdeProcessLog(LOG_NAME),
            kind=CompressibleFluidsParameters,
        )

    assert "measured on reference.length, 7" in caplog.text


def test_the_scramjet_case_authors_the_narrowest_obstacle_as_its_length() -> None:
    """Which obstacle length closes Re is a fact the case states, not one it implies."""
    parameters = parameters_of(
        compose_case("engines/scramjet"), CompressibleFluidsParameters
    )

    assert parameters.freestream_length == "min_transverse"


def test_the_freestream_length_policy_chooses_which_obstacle_closes_reynolds() -> None:
    """Two cylinders, the first the larger: by the default policy the length is the
    first obstacle's diameter, by `min_transverse` the narrowest extent of any
    obstacle."""
    run_cfg = compose_case("testing/minimal_compressible", UNIT_VARIANTS["lattice"])
    grid = resolve_discretization(run_cfg.simulation.discretization).spatial.grid
    centre = [present(grid)[0] // 3, present(grid)[1] // 2]
    obstacles = [cylinder(centre, radius, grid=present(grid)) for radius in (5.0, 2.0)]
    authored = parameters_of(run_cfg, CompressibleFluidsParameters).model_copy(
        update={**FREESTREAM, "dynamic_viscosity": None}
    )

    def length(policy: str | None) -> float:
        closed = complete_physics_parameters(
            run_cfg,
            authored.model_copy(update={"freestream_length": policy}),
            obstacles=obstacles,
            kind=CompressibleFluidsParameters,
        )
        return present(present(closed.reference).length)

    narrowest = min(obstacle_transverse_length(obstacle, 1.0) for obstacle in obstacles)
    assert length("min_transverse") == pytest.approx(narrowest, rel=RTOL)
    assert length(None) == pytest.approx(10.0, rel=RTOL)
    assert narrowest < 10.0

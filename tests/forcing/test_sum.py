# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
``forcing_term: {type: sum}`` (neurde/forcing/laws/sum.py): several laws acting together
as one, on both solver families.

Sources add and so do the slopes of the responses, so a sum is the law of its terms,
exactly.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch
from neurde.config.components.forcing import SumForcingTermConfig
from neurde.forcing import forcing_law_classes, forcing_law_types
from neurde.forcing.laws.sum import SumForcing
from pydantic import ValidationError
from tests.support.cases import compose_case
from tests.support.finite_volume_solver import finite_volume_solver
from tests.support.lbm import lbm_solver
from tests.support.solvers import build_solver, rollout_from_case_initialize


def constant(force: float) -> str:
    return f"{{type: constant, force: [{force}, 0.0]}}"


def darcy(grain: float, *, force: float | None = None, forchheimer: bool = True) -> str:
    drive = "" if force is None else f", force: [{force}, 0.0]"
    return (
        f"{{type: darcy_forchheimer, grain_diameter: {grain}, "
        f"forchheimer: {str(forchheimer).lower()}{drive}}}"
    )


def box(body: str, *extra: str, steps: int = 10, case: str = "poiseuille/channel"):
    """The (solver, run, discretization) of a periodic box forced by *body*."""
    run_cfg = compose_case(
        case,
        [
            f"case.discretization.temporal.grid={steps}",
            "~case.boundary_conditions",
            "++case.boundary_conditions={Periodic: {axes: [x, y]}}",
            "~case.physics.forcing_term",
            f"+case.physics.forcing_term={body}",
            *extra,
        ],
    )
    solver, discretization = build_solver(run_cfg)
    return solver, run_cfg, discretization


def velocity(body: str, *extra: str, steps: int = 10) -> np.ndarray:
    solver, run_cfg, discretization = box(body, *extra, steps=steps)
    _, observables = rollout_from_case_initialize(
        solver, run_cfg, discretization, steps=steps
    )
    return observables["velocity"][0, 0, -1].mean(dim=0).numpy()


def sum_of(*terms: str) -> str:
    return f"{{type: sum, terms: [{', '.join(terms)}]}}"


def test_a_sum_of_two_constants_is_one_constant() -> None:
    both = velocity(sum_of(constant(1e-5), constant(2e-5)))
    one = velocity(constant(3e-5))

    np.testing.assert_allclose(both, one, rtol=1e-12)


def test_a_sum_is_the_exact_trapezoid_of_its_terms_slopes_added() -> None:
    """
    A drag with a driving ``G`` is the same law as the drag and a constant ``eps G``:

    the forces add, and a nonlinear term makes the whole half step iterate (stiff rates,
    so the iteration matters).
    """
    eps, force = 0.5, 0.2
    medium = f"++case.porous_medium={{value: {eps}}}"

    alone = velocity(darcy(3.0, force=force), medium, steps=6)
    summed = velocity(sum_of(darcy(3.0), constant(eps * force)), medium, steps=6)

    np.testing.assert_allclose(summed, alone, rtol=1e-12)


def test_the_slopes_of_two_drags_add() -> None:
    """Two Darcy drags are one: ``1 / K`` adds, and ``K`` goes as the grain squared, so grains
    of 4 and 3 cells are a medium of ``1 / sqrt(1/16 + 1/9) = 2.4`` cells. Read in the first
    steps, at rates of a step: a steady flow balances the force whatever the response."""
    eps, force = 0.5, 0.02
    medium = f"++case.porous_medium={{value: {eps}}}"
    drive = darcy(4.0, force=force, forchheimer=False)
    other = darcy(3.0, forchheimer=False)

    summed = velocity(sum_of(drive, other), medium, steps=3)
    single = velocity(darcy(2.4, force=force, forchheimer=False), medium, steps=3)

    np.testing.assert_allclose(summed, single, rtol=1e-12)


def test_a_stateful_term_keeps_the_carry_it_would_alone() -> None:
    """The coefficients of a ``random_modes`` term in a sum are the ones it has by
    itself, the constant beside it being stateless, and a checkpoint of the sum restores
    them."""
    modes = (
        "{type: random_modes, seed: 3, correlation_time: 5.0, "
        "variance: 1.0e-11, maximum_mode: 2.0}"
    )
    case = "testing/minimal_random_modes"
    grid = "case.discretization.spatial.grid=[16,16]"
    solver, run_cfg, discretization = box(modes, grid, steps=5, case=case)
    rollout_from_case_initialize(solver, run_cfg, discretization, steps=5)
    alone = lbm_solver(solver).forcing_term
    assert alone is not None and alone.carry is not None

    solver, run_cfg, discretization = box(
        sum_of(modes, constant(1e-6)), grid, steps=5, case=case
    )
    rollout_from_case_initialize(solver, run_cfg, discretization, steps=5)
    law = lbm_solver(solver).forcing_term
    assert isinstance(law, SumForcing) and law.stateful
    assert law.carry is not None
    modes_carry, constant_carry = law.carry["terms"]

    assert constant_carry is None
    torch.testing.assert_close(
        modes_carry["coefficients"], alone.carry["coefficients"], rtol=0.0, atol=0.0
    )
    saved = law.checkpoint_state()
    assert saved is not None
    law.carry = None
    law.load_checkpoint_state(saved)
    assert law.carry is not None
    torch.testing.assert_close(
        law.carry["terms"][0]["coefficients"],
        alone.carry["coefficients"],
        rtol=0.0,
        atol=0.0,
    )


def test_a_checkpoint_without_a_carry_restores_a_sum_with_none() -> None:
    solver, _, _ = box(sum_of(constant(1e-5), constant(2e-5)))
    law = lbm_solver(solver).forcing_term
    assert isinstance(law, SumForcing)
    law.carry = {"terms": [None, None]}

    law.load_checkpoint_state({})

    assert law.carry is None


def test_a_driven_knob_goes_to_the_one_term_that_has_it() -> None:
    solver, _, _ = box(sum_of("{type: linear, rate: 1e-4}", constant(1e-5)))
    law = lbm_solver(solver).forcing_term
    assert isinstance(law, SumForcing)

    law.set_driven("rate", 2.0e-4)

    linear = law.laws[0]
    assert float(getattr(linear, "rate")) == pytest.approx(2.0e-4)
    assert law.steered


def test_a_knob_two_terms_have_is_refused_not_guessed() -> None:
    solver, _, _ = box(
        sum_of("{type: linear, rate: 1e-4}", "{type: linear, rate: 3e-4}")
    )
    law = lbm_solver(solver).forcing_term
    assert isinstance(law, SumForcing)

    with pytest.raises(ValueError, match="2 terms with a driven parameter 'rate'"):
        law.set_driven("rate", 2.0e-4)


def test_a_sum_has_two_terms_and_states_how_the_total_is_centered() -> None:
    one = {"type": "sum", "terms": [{"type": "constant", "force": [1.0, 0.0]}]}
    with pytest.raises(ValidationError):
        SumForcingTermConfig.model_validate(one)

    term = {"type": "constant", "force": [1.0, 0.0], "force_centering": "explicit"}
    with pytest.raises(ValidationError, match="a sum states it, not a term"):
        SumForcingTermConfig.model_validate(
            {"type": "sum", "terms": [term, term | {"force_centering": None}]}
        )

    with pytest.raises(ValidationError):
        SumForcingTermConfig.model_validate(
            {
                "type": "sum",
                "terms": [
                    {"type": "constant", "force": [1.0, 0.0]},
                    {"type": "multipole_sources", "sources": []},
                ],
            }
        )


def test_the_classes_of_a_sum_are_its_terms() -> None:
    config = SumForcingTermConfig.model_validate(
        {
            "type": "sum",
            "terms": [
                {"type": "constant", "force": [1.0, 0.0]},
                {"type": "darcy_forchheimer", "grain_diameter": 4.0},
            ],
        }
    )

    assert forcing_law_types(config) == ("constant", "darcy_forchheimer")
    assert [law.implicit_stepping for law in forcing_law_classes(config)] == [
        False,
        True,
    ]


def test_a_term_the_lbm_has_no_application_for_refuses_the_sum() -> None:
    with pytest.raises(NotImplementedError, match="uniform_energy"):
        box(sum_of(constant(1e-5), "{type: uniform_energy, rate: 1.0}"))


def test_a_finite_volume_step_takes_a_sum_of_laws_and_solves_the_half_step_of_a_drag() -> (
    None
):
    finite_volume = "testing/finite_volume_weakly_compressible_2d"
    run_cfg = compose_case(
        finite_volume,
        [
            "++case.physics.forcing_term="
            + sum_of(constant(1e-5), "{type: linear, rate: 1e-4}"),
        ],
    )
    solver, _ = build_solver(run_cfg)
    assert not finite_volume_solver(solver).implicit_forcing

    run_cfg = compose_case(
        finite_volume,
        [
            "++case.physics.forcing_term=" + sum_of(constant(1e-5), darcy(8.0)),
            "++case.porous_medium={value: 0.5}",
        ],
    )
    solver, _ = build_solver(run_cfg)
    assert finite_volume_solver(solver).implicit_forcing

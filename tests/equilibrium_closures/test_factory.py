# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
`neurde/equilibrium_closures/__init__.py` and `neurde/solver/lbm/collisions/__init__.py`:

``input_observables: all`` is resolved from the context the model is built on, not from
a list every caller restates.
"""

from __future__ import annotations

from neurde.equilibrium_closures import get_equilibrium
from neurde.equilibrium_closures.learned.equilibrium import LearnedEquilibrium
from neurde.logging import NeurdeProcessLog
from tests.support.cases import compose_case
from tests.support.contexts import case_context

CASE = "testing/minimal"


def test_a_learned_closure_that_takes_all_observables_takes_the_contexts() -> None:
    run_cfg = compose_case(CASE, ["task.population=F"], task="train_closure")
    context = case_context(run_cfg)
    assert run_cfg.equilibrium_closures is not None
    learned = run_cfg.equilibrium_closures["F"].model_copy(
        update={"input_observables": "all"}
    )

    built = get_equilibrium(
        learned,
        "F",
        run_cfg.simulation.lattice,
        context=context,
        logger=NeurdeProcessLog.null("tests.solver.lbm.equilibriums"),
    )

    assert isinstance(built, LearnedEquilibrium)
    assert built.model_config.input_observables == context.core_observables

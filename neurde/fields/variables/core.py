# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The clock variables that every run declares, and which of them a rollout records.

The clock is ``time``, ``dt``, ``time_convection`` and ``time_index``. The file also
holds the policy for which of them a rollout records. It is separate from the catalog
because every run needs these variables whatever its physics or solver. The registry,
the scoped tables and the surrogate solver import it.
"""

from __future__ import annotations

from collections.abc import Mapping

from neurde.fields.variables.spec import FramePolicy, VariableSpec

# The clock every run keeps, whatever its physics and solver: elapsed time,
# the step it advances by, the convective clock and the accepted-step index.
# All four are scalars, and they are the only clock -- a solver reads them
# rather than keeping its own copy.
CORE_CLOCK: Mapping[str, FramePolicy] = {
    "time": "convert",
    "dt": "convert",
    "time_convection": "passthrough",
    "time_index": "passthrough",
}

# The step is what the clock advances by, not something a reader recovers the
# rollout from: `time` and `time_index` already say where each record is.
CLOCK_UNRECORDED: frozenset[str] = frozenset({"dt"})


def horizon_variables() -> tuple[VariableSpec, ...]:
    """
    Return the variables that carry the clock of a surrogate's horizon.

    A surrogate steps through recorded frames, and the dataset hands it the time and the
    step count of each frame of the horizon (see
    ``neurde.fields.constants.HORIZON_KEYS``). The owner of each is ``surrogate``. A
    rollout records neither: ``time`` and ``time_index`` already say where each record
    is.

    Returns:
        One spec for each table. The times convert between unit systems.
    """
    return tuple(
        VariableSpec(
            name,
            "observables",
            "convert" if name == "horizon_time" else "passthrough",
            record=False,
            owner="surrogate",
        )
        for name in ("horizon_time", "horizon_index")
    )


def core_variables() -> tuple[VariableSpec, ...]:
    """
    Return the variables that every run has, whatever contributes to it.

    The variables are the clock, as observables: ``time``, ``dt``, ``time_index`` and
    ``time_convection`` (see ``neurde/simulation/clock.py``). The owner of each is
    ``core``.

    Returns:
        One spec for each clock variable. A rollout records all of them except ``dt``.
    """
    return tuple(
        VariableSpec(
            name,
            "observables",
            policy,
            record=name not in CLOCK_UNRECORDED,
            owner="core",
        )
        for name, policy in CORE_CLOCK.items()
    )

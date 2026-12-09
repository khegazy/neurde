# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The viscous times that every solver records for the relaxation of a population.

A viscous time is a time. The units convert it between unit systems, and the run records
it. It is the same quantity on every solver (``t`` of ``tau_c = t + dt / 2``,
:func:`neurde.units.relaxation.step_rate`).

The calculators, the context, the forcing laws, the physics and the coarse-graining code
import these helpers. The file is separate so that they share one spelling and import no
component for it.
"""

from __future__ import annotations

from neurde.fields.variables.spec import VariableSpec
from neurde.units.dimension import TIME


def viscous_time_key(label: str) -> str:
    """
    Build the name under which the viscous time of a population is recorded.

    Args:
        label: The label of the population.

    Returns:
        The name ``viscous_time_<label>``.
    """
    return f"viscous_time_{label}"


def viscous_time_variable(label: str, *, owner: str) -> VariableSpec:
    """
    Declare the viscous time of one population.

    The variable holds the viscous time that the step asked of the hydrodynamic modes of
    population *label*. It is the time of the physics, after the closures and floors of
    the flow. For the lattice those are the eddy term and the boundary floor. For the
    finite-volume step they are the vacuum cap and the floor. The time is taken before
    any numerical stabilizer. For the lattice, ``stability_scale`` and
    ``momentum_time_scale`` record what the stabilizer did to the mass population.
    The finite-volume step has no such variable.

    The variable is a time. The units convert it between unit systems, and the run
    records it. It is the same quantity on every solver (``t`` of
    ``tau_c = t + dt / 2``, :func:`neurde.units.relaxation.step_rate`).

    Args:
        label: The label of the population.
        owner: The contributor that declares the variable.

    Returns:
        The mesoscopic spec of the viscous time, converted and recorded.
    """
    return VariableSpec(
        viscous_time_key(label),
        "mesoscopic",
        "convert",
        record=True,
        owner=owner,
        dimension=TIME,
    )


def thermal_time_variable(*, owner: str) -> VariableSpec:
    """
    Declare the viscous-convention time of the heat flux of a gas.

    The variable holds ``t / Pr``, where ``t`` is the viscous time of the momentum
    population and ``Pr`` is the Prandtl number
    (:meth:`GasThermodynamics.thermal_time`). The heat flux is a mode of the populations
    and not a population. The run records its time beside their times
    (:func:`viscous_time_variable`), as a time like them.

    Args:
        owner: The contributor that declares the variable.

    Returns:
        The mesoscopic spec of the heat-flux time, converted and recorded.
    """
    return VariableSpec(
        "thermal_time",
        "mesoscopic",
        "convert",
        record=True,
        owner=owner,
        dimension=TIME,
    )

# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Build the forcing law of a finite-volume solver: its centering and its applicator.

The file holds ``attach_forcing`` and the two steps it takes. It also holds the checks that
refuse a forcing law, a centering or a transport that the finite-volume step cannot combine.

``FiniteVolumeSolver`` calls ``attach_forcing`` when it attaches its physics. It is a separate file
so that these checks stay out of ``solver.py``. It imports the applicator inside
``attach_forcing``, when the call runs.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from neurde.config.components.forcing import (
    CenteredForcingTermConfig,
    ForceCentering,
    LinearForcingTermConfig,
)
from neurde.config.finite_volume_policy_models import SemiLagrangianTransportConfig
from neurde.forcing import (
    ForcingLaw,
    forcing_law_classes,
    forcing_law_types,
    get_forcing_law,
)
from neurde.physics_schemes.common.capabilities import GasConstant

if TYPE_CHECKING:
    from neurde.config.components.physics import PhysicsConfig
    from neurde.solver.finite_volume.solver import FiniteVolumeSolver

STEPPED_CHANNELS = frozenset({"momentum", "energy"})
"""The continuum channels that the finite-volume step turns into population sources."""


REEVALUATING_CENTERINGS: frozenset[ForceCentering] = frozenset(
    {"midpoint", "trapezoid", "trapezoid_corrector"}
)
"""
The centerings that evaluate the law again at a predicted state.

They evaluate it after the step's own evaluation has moved the carry of a stateful law.
"""


def build_forcing_law(
    solver: FiniteVolumeSolver, physics_config: PhysicsConfig
) -> ForcingLaw[Any] | None:
    """
    Build the optional mechanical force law for the continuum source assembly.

    Args:
        solver: The finite-volume solver. It gives the physics, the layout and the numeric.
        physics_config: The physics configuration. Its ``forcing_term`` names the law.

    Returns:
        The law, on the solver's device and dtype. ``None`` when the case has no
        ``forcing_term``.

    Raises:
        RuntimeError: If the solver has no physics attached.
        NotImplementedError: If the physics has no gas constant, if the case asks for a
            distributed solenoidal force, or if a law has a channel that the step does
            not stage.
    """
    physics = solver.physics
    if physics is None:
        raise RuntimeError(
            "finite-volume solver forcing_term requires an attached physics"
        )
    forcing_config = physics_config.forcing_term
    if forcing_config is None:
        return None
    if not isinstance(physics, GasConstant):
        raise NotImplementedError(
            f"finite-volume solver forcing_term needs the gas constant the force on the populations is "
            f"written with, which {type(physics).__name__} has none of."
        )

    if (
        isinstance(forcing_config, LinearForcingTermConfig)
        and forcing_config.solenoidal
        and solver.context.layout.enabled
    ):
        raise NotImplementedError(
            "Distributed solenoidal forcing on the finite-volume solver is not enabled."
        )

    forcing_term = get_forcing_law(solver.context, physics, physics_config)
    if forcing_term is None:
        return None
    for name, law_class in zip(
        forcing_law_types(forcing_config), forcing_law_classes(forcing_config)
    ):
        if law_class.channels - STEPPED_CHANNELS:
            raise NotImplementedError(
                "finite-volume solver does not step a mass source or a quadrupole stress yet "
                f"({name} on {type(physics).__name__})"
            )
    forcing_term = forcing_term.to(
        device=solver.numeric.device, dtype=solver.numeric.dtype
    )
    forcing_term.spatial_update()
    return forcing_term


def resolve_force_centering(
    solver: FiniteVolumeSolver, physics_config: PhysicsConfig
) -> ForceCentering:
    """
    Resolve the force centering of the solver.

    The centering of the ``forcing_term`` wins. Otherwise the centering of the solver
    applies, which is ``explicit`` unless the case says otherwise.

    Args:
        solver: The finite-volume solver.
        physics_config: The physics configuration.

    Returns:
        The force centering.
    """
    forcing = physics_config.forcing_term
    if (
        isinstance(forcing, CenteredForcingTermConfig)
        and forcing.force_centering is not None
    ):
        return forcing.force_centering
    return solver.force_centering


def attach_forcing(solver: FiniteVolumeSolver, physics_config: PhysicsConfig) -> None:
    """
    Build the continuum law, resolve the centering and install the applicator.

    The function sets ``forcing_term``, ``force_centering``, ``implicit_forcing`` and
    ``force_applicator`` on the solver.

    Args:
        solver: The finite-volume solver.
        physics_config: The physics configuration.

    Raises:
        NotImplementedError: If a law that follows the velocity stiffly does not use the
            explicit centering, if a stateful law uses a centering that evaluates it again,
            or if the semi-Lagrangian transport uses another centering than the explicit one.
    """
    from neurde.solver.finite_volume.forcing.applicator import (
        FiniteVolumeForceApplicator,
    )

    solver.forcing_term = build_forcing_law(solver, physics_config)
    solver.force_centering = resolve_force_centering(solver, physics_config)
    forcing_config = physics_config.forcing_term
    solver.implicit_forcing = forcing_config is not None and any(
        law_class.implicit_stepping for law_class in forcing_law_classes(forcing_config)
    )
    if solver.implicit_forcing and solver.force_centering != "explicit":
        raise NotImplementedError(
            "a law that follows the velocity stiffly has its half step solved at the "
            "start of the step (force_centering: explicit); "
            f"{solver.force_centering!r} reads the force at a predicted state"
        )
    if (
        solver.forcing_term is not None
        and solver.forcing_term.stateful
        and solver.force_centering in REEVALUATING_CENTERINGS
    ):
        raise NotImplementedError(
            "a stateful forcing law advances its carry once per accepted step: "
            "use force_centering: explicit"
        )
    if (
        isinstance(solver.config.transport, SemiLagrangianTransportConfig)
        and solver.force_centering != "explicit"
    ):
        raise NotImplementedError(
            "the semi-Lagrangian transport stages its sources at the start of the step "
            f"(force_centering: explicit); {solver.force_centering!r} is the face-flux "
            "transport's time-centred corrector"
        )
    solver.force_applicator = FiniteVolumeForceApplicator(solver)


__all__ = [
    "attach_forcing",
    "build_forcing_law",
    "resolve_force_centering",
]

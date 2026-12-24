# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The build of the mechanical ``forcing_term`` of an LBM solver, and the gates it runs.

:func:`build_forcing_term` is the factory the solver calls. The gates refuse a forcing law
that the solver's physics path, process group or lattice cannot carry. The factory runs
them, so the build and its checks sit in one file. :func:`refresh_forcing_buffers` rebuilds
the buffers of the term when the grid changes.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Literal

from neurde.config.components.forcing import CenteredForcingTermConfig
from neurde.equilibrium_closures.numeric.entropic import Entropic
from neurde.equilibrium_closures.numeric.mhd import (
    MhdFEquilibrium,
    MhdGEquilibrium,
)
from neurde.equilibrium_closures.numeric.polynomial import Polynomial
from neurde.forcing import (
    ForcingLaw,
    forcing_law_classes,
    forcing_law_types,
    get_forcing_law,
)
from neurde.physics_schemes.mhd.physics import MHD
from neurde.physics_schemes.shallow_water.physics import ShallowWater
from neurde.physics_schemes.weakly_compressible_isothermal_fluids.physics import (
    WeaklyCompressibleIsothermalFluids,
)
from neurde.runtime.distributed.collectives import process_group_ready
from neurde.solver.lbm.boundaries.domain.wall import Wall
from neurde.solver.lbm.collisions.bgk.bgk import BGK
from neurde.solver.lbm.collisions.entropic.entropic import EntropicBGK
from neurde.solver.lbm.collisions.kbc.kbc import KBC
from neurde.solver.lbm.collisions.learned_relaxation_rate.learned_relaxation_rate import (
    LearnedRelaxationRate,
)
from neurde.solver.lbm.collisions.mrt.mrt import MRT

if TYPE_CHECKING:
    from neurde.config.components.physics import PhysicsConfig
    from neurde.lattice import Lattice
    from neurde.solver.lbm.solver import LBMSolver

ForcingPath = Literal["weak_fluid", "mechanical_mhd", "shallow_water"]

_GUO_VALIDATED_LATTICES = frozenset({("D2Q9", 9), ("D3Q27", 27)})


def _require_learned_closure_labels(solver: LBMSolver) -> None:
    expected = set(solver.dist_labels)
    actual = set(solver.equilibria)
    if actual != expected:
        raise NotImplementedError(
            f"forcing_term requires equilibria {sorted(expected)}, "
            f"got {sorted(actual)}."
        )


def _require_weak_fluid_path(solver: LBMSolver) -> None:
    _require_learned_closure_labels(solver)
    if not isinstance(solver.equilibria["F"], (Polynomial, Entropic)):
        raise NotImplementedError(
            "Weak-fluid Guo forcing requires a Polynomial or Entropic equilibrium: the "
            "Guo kernel is the derivative of the second-order equilibrium, which the "
            "product-form one matches through the second moment."
        )


def _require_mechanical_mhd_path(solver: LBMSolver) -> None:
    if solver.context.grid.D != 2:
        raise NotImplementedError("MHD forcing is currently enabled only for 2D.")
    _require_learned_closure_labels(solver)
    if not isinstance(solver.equilibria["F"], MhdFEquilibrium) or not isinstance(
        solver.equilibria["Gmag"], MhdGEquilibrium
    ):
        raise NotImplementedError(
            "MHD forcing requires MhdFEquilibrium and MhdGEquilibrium."
        )


def _require_shallow_water_path(solver: LBMSolver) -> None:
    if solver.context.grid.D != 2:
        raise NotImplementedError(
            "Shallow-water forcing is currently enabled only for 2D."
        )
    _require_learned_closure_labels(solver)
    equilibrium = solver.equilibria["F"]
    if not isinstance(equilibrium, Polynomial) or equilibrium.physics_type != "swe":
        raise NotImplementedError(
            "Shallow-water forcing requires a Polynomial SWE equilibrium."
        )


def _validate_forcing_distributed(solver: LBMSolver, *, path: ForcingPath) -> None:
    dd = solver.context.layout
    if not dd.enabled:
        return
    if path != "weak_fluid":
        raise NotImplementedError(
            "Distributed MHD/shallow-water forcing is not enabled."
        )
    protected = dd.mesh_shape[: min(2, len(dd.mesh_shape))]
    if not dd.mesh_shape or any(size != 1 for size in protected):
        raise NotImplementedError(
            "Distributed weak-fluid forcing requires mesh_shape[0:2] == 1."
        )
    if not dd.periodic:
        raise NotImplementedError(
            "Distributed forcing_term requires a periodic decomposition."
        )
    if not process_group_ready():
        raise RuntimeError("Distributed forcing_term requires torch.distributed.")


def refresh_forcing_buffers(solver: LBMSolver) -> None:
    """
    Refresh the forcing buffers from the solver's active discretization.

    The function checks nothing. The gates of this file run when the solver builds the
    term.

    Args:
        solver: The LBM solver. A solver without a ``forcing_term`` is left as it is.
    """
    term = solver.forcing_term
    if term is not None:
        term.spatial_update()


def validate_guo_lattice(lattice: Lattice) -> None:
    """
    Check that *lattice* is one of the regression-tested Guo lattices.

    The lattice may be shifted: a periodic box at rest gains exactly ``F`` of momentum per
    step on a shifted D2Q9 and D3Q27 (``tests/solver/lbm/forcing/test_build.py``).

    Args:
        lattice: The lattice of the solver.

    Raises:
        NotImplementedError: If the lattice is not D2Q9 or D3Q27.

    References:
        - [@Guo2002a]: the Guo forcing.
    """
    if (lattice.name, lattice.Q) not in _GUO_VALIDATED_LATTICES:
        raise NotImplementedError(
            "Guo forcing is currently validated only for D2Q9 and D3Q27, shifted or not."
        )


def _bound_forcing_law(
    solver: LBMSolver, physics_config: PhysicsConfig
) -> ForcingLaw[Any]:
    """
    Build the law that the physics config names, on the solver's device, dtype and grid.

    Returns:
        The bound forcing law.
    """
    law = get_forcing_law(solver.context, solver.physics, physics_config)
    assert law is not None
    law = law.to(device=solver.numeric.device, dtype=solver.numeric.dtype)
    law.spatial_update()
    return law


def _build_multipole_forcing(
    solver: LBMSolver, physics_config: PhysicsConfig
) -> ForcingLaw[Any]:
    """
    Build the multipole law under the gates of its derivation.

    The Chapman-Enskog derivation of [@Xiao2025] is for BGK relaxation. The collision
    reports that relaxation per cell (``time_scale``), so the collision must be a BGK, an
    entropic BGK or a learned relaxation rate. The sources are placed on the global grid and differenced on the local
    tile, so the run must have one rank.

    Returns:
        The bound multipole law.
    """
    if not isinstance(solver.collision, (BGK, EntropicBGK, LearnedRelaxationRate)):
        raise NotImplementedError(
            "multipole_sources forcing supports BGK, entropic BGK and learned relaxation "
            "rate collisions: the source prefactor (1 - 1/2 tau) needs the time scale of "
            "a BGK step."
        )
    if solver.context.layout.enabled:
        raise NotImplementedError(
            "multipole_sources forcing is not distributed: the sources are placed "
            "on the global grid and the quadrupole is differenced on the local tile."
        )
    forcing_term = _bound_forcing_law(solver, physics_config)
    forcing_term.validate_time_step(1.0)
    return forcing_term


def build_forcing_term(
    solver: LBMSolver, physics_config: PhysicsConfig
) -> ForcingLaw[Any] | None:
    """
    Build and validate the optional mechanical force for this LBM solver.

    The function refuses a ``force_centering`` and a law that has no LBM application. It
    then checks the physics path, the collision, the normalization, the units, the
    boundary conditions and the lattice that the law needs.

    Args:
        solver: The LBM solver.
        physics_config: The physics configuration. Its ``forcing_term`` names the law.

    Returns:
        The bound forcing law, or None when the configuration has no ``forcing_term``.

    Raises:
        NotImplementedError: If the law states ``force_centering``, or the law, the
            physics, the collision, the normalization, the units, the boundary
            conditions or the lattice cannot carry the force.
    """
    physics = solver.physics
    forcing_config = physics_config.forcing_term
    if forcing_config is None:
        return None
    if (
        isinstance(forcing_config, CenteredForcingTermConfig)
        and forcing_config.force_centering is not None
    ):
        raise NotImplementedError(
            "force_centering is a choice of the finite-volume step: the LBM applies its "
            "Guo source in its own scheme and reads no centering. Leave it unset."
        )
    types = forcing_law_types(forcing_config)
    classes = forcing_law_classes(forcing_config)
    for name, law_class in zip(types, classes):
        if law_class.lbm_source_application is None:
            raise NotImplementedError(
                f"forcing_term {name!r} has no LBM application: it adds to an equation "
                "the LBM's mechanical forcing does not step (the LBM applies a momentum "
                "source, or the multipole mass and force terms)."
            )
    if classes[0].lbm_source_application == "multipole":
        return _build_multipole_forcing(solver, physics_config)

    if isinstance(physics, WeaklyCompressibleIsothermalFluids):
        path: ForcingPath = "weak_fluid"
        _require_weak_fluid_path(solver)
    elif isinstance(physics, MHD):
        path = "mechanical_mhd"
        _require_mechanical_mhd_path(solver)
    elif isinstance(physics, ShallowWater):
        path = "shallow_water"
        _require_shallow_water_path(solver)
    else:
        raise NotImplementedError(
            "forcing_term supports WeaklyCompressibleIsothermalFluids, "
            "ShallowWater (2D) and MHD (2D) only (multipole_sources: acoustic and "
            "weakly compressible)."
        )

    if "random_modes" in types and path != "weak_fluid":
        raise NotImplementedError(
            "random_modes forcing currently supports only the weak-fluid path."
        )

    forcing_term = _bound_forcing_law(solver, physics_config)
    _validate_forcing_distributed(solver, path=path)

    permitted_collision = (
        (BGK, EntropicBGK, MRT, KBC, LearnedRelaxationRate)
        if path == "weak_fluid"
        else (BGK, LearnedRelaxationRate)
    )
    if not isinstance(solver.collision, permitted_collision):
        raise NotImplementedError(
            "forcing_term supports BGK, entropic BGK, MRT, KBC and the learned "
            "relaxation rate on the weak-fluid path, and BGK and the learned relaxation "
            "rate on shallow water and 2D MHD."
        )
    if solver.normalization_type == "batch":
        raise NotImplementedError(
            "forcing_term does not support normalization_type='batch'."
        )
    # The case's own system, not the solver's: the solver always computes
    # in lattice units, and a rate authored in SI would be converted into them by
    # a factor the law does not apply.
    case_units = solver.context.units.system.name
    if case_units != "lattice":
        raise NotImplementedError(
            f"forcing_term rates currently require units: lattice; got {case_units!r}."
        )
    faces = solver.boundary_conditions
    if faces is not None and (
        faces.sponge is not None
        or not all(isinstance(condition, Wall) for condition in faces.conditions)
    ):
        raise NotImplementedError(
            "forcing_term takes a domain with no boundary conditions beyond the "
            "no-slip wall, whose bounce-back of the post-collision populations "
            "carries the force; the other faces are not built for it."
        )

    validate_guo_lattice(solver.lattice)
    forcing_term.validate_time_step(1.0)
    return forcing_term


__all__ = [
    "build_forcing_term",
    "refresh_forcing_buffers",
    "validate_guo_lattice",
]

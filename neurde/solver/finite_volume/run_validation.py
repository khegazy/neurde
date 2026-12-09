# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Validate a composed finite-volume run and define AbortControls, the rollout floors.

The file is a solver-level check and so it lives with the solver. It reads the whole
``SolverRunConfig``, the forcing laws and the physics registry, which sit above the
config layer. ``neurde.config.components.solver`` holds one block.
:mod:`neurde.initialization.context` and :mod:`neurde.solver.finite_volume.solver` import this
file.

The solver policy (CFL, the transport and its knobs) lives on
:class:`~neurde.config.components.solver.FiniteVolumeSolverConfig` (``case.solver``). The fluid
transport and EOS scalars live on ``case.physics.parameters``. They are
``specific_heat_ratio``, ``prandtl`` and either the authored ``dynamic_viscosity`` or
the freestream ``mach`` and ``reynolds``, which the case system-parameters calculator
resolves.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch

from neurde.config.common.collision import BGKCollision
from neurde.config.components.solver import FiniteVolumeSolverConfig
from neurde.config.components.subgrid import (
    DYNAMIC_CLOSURES,
    BruggemanEffectiveViscosity,
    require_isothermal_population,
    require_periodic_stencil,
)
from neurde.config.finite_volume_policy_models import DugksTransportConfig
from neurde.config.plugins import load_external_plugins
from neurde.config.run_models import SolverRunConfig
from neurde.constants import STALL_CFL_RATIO, STALL_STEPS
from neurde.context.dimension import physics_dimension_from_case
from neurde.forcing import forcing_law_classes, forcing_law_types
from neurde.physics_schemes import load_plugins
from neurde.physics_schemes.base.pressure import PressureConvention
from neurde.physics_schemes.common.capabilities import StatedByPressure
from neurde.physics_schemes.registry import (
    PHYSICS_FAMILIES,
    get_physics_family,
    physics_solver_families,
)
from neurde.porous.physics import porous_family
from neurde.solver.finite_volume.physics.base import FiniteVolumePhysics
from neurde.subgrid.eddy import GRADIENT_OPERATORS
from neurde.utils.tensor import dtype_eps


def finite_volume_physics_class(
    run_cfg: SolverRunConfig,
) -> type[FiniteVolumePhysics[Any]]:
    """
    Return the class of ``case.physics`` that declares finite-volume populations.

    The physics must declare the populations that the finite-volume solver advects.

    Args:
        run_cfg: The composed run config.

    Returns:
        The physics class registered for ``run_cfg.case.physics.type``.

    Raises:
        ValueError: If the physics is not registered or declares no ``finite_volume``
            populations.
    """
    load_plugins()
    physics_type = run_cfg.case.physics.type
    if "finite_volume" not in physics_solver_families(physics_type):
        steppable = sorted(
            name for name, kind in PHYSICS_FAMILIES if kind == "finite_volume"
        )
        raise ValueError(
            f"finite-volume solver requires case.physics.type in {steppable!r}, the physics that "
            f"declare 'finite_volume' populations; got {physics_type!r}."
        )
    physics_cls = get_physics_family(physics_type, "finite_volume")
    assert issubclass(physics_cls, FiniteVolumePhysics)
    return physics_cls


def _validate_finite_volume_unshifted_lattices(
    run_cfg: SolverRunConfig, physics_cls: type[FiniteVolumePhysics[Any]]
) -> None:
    """
    Refuse a global LBM ``lattice.shifts`` in a finite-volume run.

    A nonzero global shift is inconsistent. Grad uses unshifted abscissae, and the
    peculiar and face paths do not necessarily use them. It is not a supported finite-volume
    control.

    Args:
        run_cfg: The composed run config.
        physics_cls: The physics class of the case.

    Raises:
        ValueError: If the case lattice or a population lattice has a nonzero shift.
    """
    checks: list[tuple[str, list[float] | None]] = [
        ("case.lattice.shifts", run_cfg.case.lattice.shifts),
    ]
    for contract, lat_cfg in physics_cls.authored_population_lattices(
        run_cfg.case.physics
    ).items():
        checks.append(
            (f"case.physics.population_lattices[{contract!r}].shifts", lat_cfg.shifts)
        )
    for where, shifts in checks:
        if not shifts:
            continue
        if any(abs(s) > 0.0 for s in shifts):
            raise ValueError(
                "finite-volume solver requires zero lattice.shifts "
                f"({where}={list(shifts)!r}). "
                "A finite-volume run applies no global LBM shift."
            )


def _validate_finite_volume_collision(
    run_cfg: SolverRunConfig, physics_cls: type[FiniteVolumePhysics[Any]], dim: int
) -> None:
    """
    Refuse a collision or closure that the finite-volume step cannot read.

    The finite-volume step relaxes by BGK only. It takes only the closures that need no
    populations and read the observables of the cells:

    - the gradient eddy-viscosity closures (a periodic domain, an isothermal fluid),
    - the shock viscosities (a physics with a pressure of its own),
    - the Bruggeman ratio of the medium.

    The step refuses another closure and does not run without it. It also refuses a
    stabilizer.

    Args:
        run_cfg: The composed run config.
        physics_cls: The physics class of the case.
        dim: The number of physics dimensions.

    Raises:
        ValueError: If the run states a collision, stabilizer or closure that the
            step does not take.
    """
    case = run_cfg.case
    if case.collision is not None and not isinstance(case.collision, BGKCollision):
        raise ValueError(
            f"case.collision is {case.collision.type!r}, and the finite-volume step "
            "relaxes by BGK only. Its frame hops are Grad transforms, which keep the "
            "moments of each population's contract (total order 3 for f, 2 for g) and "
            "drop every other mode, so the damping of ghost modes that MRT and the "
            "regularized collisions add is already done (a ghost rate of 1 or 0.5 changes "
            "a rollout by 1e-14), and KBC and the entropic collision need positive "
            "populations, which a Grad transform does not keep "
            "(docs/notes/plans/dugks_solver_port.md)."
        )
    stabilizer = run_cfg.stabilizer
    if stabilizer is not None:
        raise ValueError(
            f"a stabilizer ({stabilizer.type!r}) corrects the lattice step's "
            "relaxation time from its populations (the entropic scale, KBC's gamma, a "
            "learned correction), and the finite-volume step has no such correction. "
            "case.subgrid.shock is the viscosity of a shock it takes, which reads "
            "the observables of the cells."
        )
    if case.porous_medium is not None:
        porous_family(physics_cls)  # refuses a physics with no porous variant
    if case.subgrid.effective is not None and not isinstance(
        case.subgrid.effective, BruggemanEffectiveViscosity
    ):
        raise ValueError(
            f"case.subgrid.effective ({case.subgrid.effective.type!r}) is a learned "
            "closure of the lattice step's relaxation time; the finite-volume step takes "
            "the 'bruggeman' ratio of the porosity of its cells."
        )
    if case.subgrid.shock is not None:
        if physics_cls.pressure_convention is not PressureConvention.ABSOLUTE:
            raise ValueError(
                f"the {case.subgrid.shock.type!r} shock viscosity takes "
                f"ratios of the pressure of a gas, and {physics_cls.__name__} records "
                f"{physics_cls.pressure_convention.value!r} pressure."
            )
    eddy = case.subgrid.eddy
    if eddy is None:
        return
    load_external_plugins()
    closures = DYNAMIC_CLOSURES | GRADIENT_OPERATORS.keys()
    if eddy.type not in closures:
        raise ValueError(
            f"case.subgrid.eddy {eddy.type!r} is not a closure of the velocity "
            "gradient. The finite-volume step has no populations off equilibrium to "
            "read the strain from, so it takes the closures of the velocity gradient "
            f"({sorted(closures)})."
        )
    require_isothermal_population(
        f"eddy: {eddy.type}",
        physics=physics_cls.__name__,
        supported=physics_cls.subgrid_eddy_viscosity,
    )
    # The finite-volume step is not decomposed (`SolverRunConfig` refuses it).
    require_periodic_stencil(
        f"eddy: {eddy.type}",
        periodic=len(case.boundary_conditions.periodic_axes) == dim,
        obstructed=bool(case.obstacles),
        decomposed=False,
    )


def validate_finite_volume_run(run_cfg: SolverRunConfig) -> None:
    """
    Check a composed :class:`SolverRunConfig` for the finite-volume solver.

    :class:`~neurde.config.case_models.CaseConfig` owns the shared case fields
    (``discretization``, ``boundary_conditions``). This gate adds the solver
    requirements: a concrete spatial grid and length that match the dimension. The config
    already refuses a decomposed domain and a time axis that is not adaptive.

    Args:
        run_cfg: The composed run config.

    Raises:
        ValueError: If the run has an unsupported grid, physics, boundary, closure or
            forcing.
    """
    case = run_cfg.case

    spatial = case.discretization.spatial
    if spatial.grid is None or spatial.length is None:
        raise ValueError(
            "finite-volume discretization.spatial requires grid and length "
            f"(case id={case.id!r})."
        )
    dim = physics_dimension_from_case(case)
    if len(spatial.grid) != dim or len(spatial.length) != dim:
        raise ValueError(
            f"finite-volume discretization.spatial grid/length must have length {dim}; "
            f"got grid={spatial.grid}, length={spatial.length}."
        )

    physics_cls = finite_volume_physics_class(run_cfg)
    _validate_finite_volume_collision(run_cfg, physics_cls, dim)
    if case.boundary_conditions.states_pressure(dim) and not issubclass(
        physics_cls, StatedByPressure
    ):
        raise ValueError(
            "a boundary face states a state by its density and pressure (fixed_state, "
            "inlet, fixed_strip, moving_mach_shock), which "
            f"{physics_cls.__name__} cannot close into a frame state: use periodic, "
            "reflective or outflow faces."
        )
    physics_cls.validate_run(run_cfg)
    _validate_finite_volume_unshifted_lattices(run_cfg, physics_cls)
    model = physics_cls.populations
    model.equilibrium_closures_under(run_cfg.equilibrium_closures)
    solver = case.solver
    transport = (
        solver.transport if isinstance(solver, FiniteVolumeSolverConfig) else None
    )
    if (
        isinstance(transport, DugksTransportConfig)
        and transport.seed == "roe"
        and not model.has_gas_energy
    ):
        raise ValueError(
            "the 'roe' face predictor seed averages the enthalpy of an ideal gas, and "
            f"{physics_cls.__name__}'s populations {[p.label for p in model.populations]} "
            "carry no gas energy: use 'average' or 'muscl'."
        )
    forcing = case.physics.forcing_term
    energy_laws = (
        []
        if forcing is None
        else [
            name
            for name, law in zip(
                forcing_law_types(forcing), forcing_law_classes(forcing)
            )
            if "energy" in law.channels
        ]
    )
    if energy_laws and not model.has_gas_energy:
        raise ValueError(
            f"a {energy_laws[0]} source enters the energy equation, and "
            f"{physics_cls.__name__}'s populations {[p.label for p in model.populations]} "
            "carry no gas energy to take it (an isothermal bath absorbs a heat source, "
            "and shallow-water energy is not independent of h and u): use a gas "
            "physics (compressible_fluids)."
        )


@dataclass(frozen=True, slots=True)
class AbortControls:
    """
    When a finite-volume rollout gives up: the floors that its trials must not pass.

    Args:
        cfl_min: The CFL number below which a refusal ends the run
            (``solver_stopped:cfl_min``).
        min_dt: An absolute floor on a refused step, in the time unit of the solver, or
            None for the floor of the clock.
        stall_cfl_ratio: The fraction of ``cfl`` under which a step counts toward
            ``stall_steps``.
        stall_steps: The number of accepted steps in a row under ``stall_cfl_ratio``
            that ends the run (``solver_stopped:cfl_stalled``).
    """

    # The CFL number below which a refused step ends the run. It is the `case.solver`
    # value, else the machine epsilon of the dtype.
    cfl_min: float
    # The absolute floor on a refused step, in the time unit of the solver. `None` takes
    # the floor of the clock.
    min_dt: float | None
    # The fraction of `cfl` under which an accepted step counts as stalled. The default
    # is `STALL_CFL_RATIO`.
    stall_cfl_ratio: float
    # The number of stalled accepted steps in a row that ends the run. The default is
    # `STALL_STEPS`.
    stall_steps: int

    @classmethod
    def for_dtype(
        cls, dtype: torch.dtype, stated: FiniteVolumeSolverConfig
    ) -> AbortControls:
        """
        Return the abort controls of a run in a dtype.

        The ``case.solver`` block overrides the defaults. A control that
        the block leaves ``None`` takes its default.

        ``cfl_min`` defaults to the machine epsilon of ``dtype``. The CFL number is the
        fraction of a cell that the fastest signal crosses in a step. Below ``eps`` a
        step moves information by less than roundoff relative to the cell, so halving it
        again cannot change the outcome.

        ``min_dt`` stays ``None``, the floor of the clock (see
        :class:`~neurde.solver.finite_volume.timestepping.policy.FiniteVolumeTimeStepping`).
        ``stall_cfl_ratio`` and ``stall_steps`` are patience. They default to
        ``STALL_CFL_RATIO`` (``1e-3``) and ``STALL_STEPS`` (1000). The CFL number creeps
        by 1.05 per accepted step and halves per refusal. It recovers only while fewer
        than ``ln 1.05 / (ln 1.05 + ln 2) = 6.6 %`` of the trials are refused.

        ``STALL_STEPS`` is about seven times the ``ln(1e3) / ln(1.05) = 142`` accepted
        steps. The CFL number needs that many to creep from ``1e-3`` of its base back to
        its base.

        Args:
            dtype: The dtype of the run.
            stated: The finite-volume solver block of the case.

        Returns:
            The controls, with the defaults filled in.

        Raises:
            TypeError: If ``dtype`` is not a ``torch.dtype``.
        """
        if not isinstance(dtype, torch.dtype):
            raise TypeError(f"dtype must be torch.dtype, got {type(dtype)!r}")
        return cls(
            cfl_min=stated.cfl_min if stated.cfl_min is not None else dtype_eps(dtype),
            min_dt=stated.min_dt,
            stall_cfl_ratio=stated.stall_cfl_ratio
            if stated.stall_cfl_ratio is not None
            else STALL_CFL_RATIO,
            stall_steps=(
                stated.stall_steps if stated.stall_steps is not None else STALL_STEPS
            ),
        )


def validate_finite_volume_prandtl(prandtl: float, *, dtype: torch.dtype) -> None:
    """
    Check that the Prandtl number is in the range of the D2Q16 quasi-equilibrium.

    The quasi-equilibrium supports ``0 < Pr <= 1``.

    Args:
        prandtl: The Prandtl number.
        dtype: The dtype of the run, which sets the roundoff tolerance of the upper
            bound.

    Raises:
        ValueError: If ``prandtl`` is not positive or exceeds 1 by more than the machine
            epsilon of ``dtype``.
    """
    if prandtl <= 0.0:
        raise ValueError("prandtl must be positive.")
    if prandtl > 1.0 + dtype_eps(dtype):
        raise ValueError(
            "The D2Q16 quasiequilibrium implementation only supports prandtl <= 1."
        )

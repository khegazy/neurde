# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The completion of a case's physics parameters and the declaration of its units.

The context builder asks a physics class for both before any physics exists. A case
often authors less than the full set that a physics runs on. A flow past an obstacle
states a Mach and a Reynolds number, and the speed and the viscosity follow from them and
a reference length. :func:`complete_parameters` fills those in, runs the hook of the case,
and refuses what it still cannot derive. The file also holds the pieces that it uses: what
a hook receives, the freestream closure over a reference length, and how the hook is
found. :func:`declare_physics_units` adds what the physics contributes to the unit table.

It is separate from ``BasePhysics`` because the context builder calls these functions with
a physics class and not an instance. ``BasePhysics`` imports ``declare_physics_units`` from
here.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import torch
from pydantic import BaseModel

from neurde.fields.variables.registry import Variables
from neurde.fields.variables.spec import declared_dimensions
from neurde.physics_schemes.base.freestream import (
    apply_freestream_closure,
    resolve_freestream_hold,
    with_reference_length,
)
from neurde.units.table import Units
from neurde.utils.dict_utils import NOTHING

if TYPE_CHECKING:
    from neurde.config.physics.base import BaseParameters
    from neurde.config.run_models import SolverRunConfig
    from neurde.context.numeric import Numeric
    from neurde.grid import SpatialGrid
    from neurde.logging import NeurdeProcessLog
    from neurde.obstacles.case_obstacles import CaseObstacles
    from neurde.obstacles.geometry import BaseObstacle
    from neurde.physics_schemes.base.physics import BasePhysics
    from neurde.physics_schemes.base.physics_parameters import BasePhysicsParameters


ParametersHookFn = Callable[["ParametersHookContext"], "BaseModel | None"]


@dataclass(frozen=True, slots=True)
class ParametersHookContext:
    """
    What the registered ``parameters`` hook of a case receives.

    Args:
        case_id: The id of the case. Error messages name it.
        parameters: The authored parameters after the freestream closure.
        obstacles: The obstacles of the case.
        initial_conditions: The ``initial_conditions`` block of the case.
        physics_type: The registered name of the physics.
        grid: The grid of the run.
        members: The realizations of the run (``N_simulations``). A hook that takes a mean
            over a batch uses it.
        device: The device of the run. ``None`` means that it is not stated.
        dtype: The floating-point type of the run. ``None`` means that it is not stated.
        logger: The process log of the run. ``None`` means that there is none.
    """

    case_id: str
    parameters: BaseModel
    obstacles: CaseObstacles
    initial_conditions: Mapping[str, Any]
    physics_type: str
    grid: SpatialGrid
    members: int = 1
    device: torch.device | str | None = None
    dtype: torch.dtype | None = None
    logger: NeurdeProcessLog | None = None

    def parameters_as[ParametersT: BaseModel](
        self, cls: type[ParametersT]
    ) -> ParametersT:
        """
        Return the parameters as the own class of the physics.

        A hook for one physics reads them so.

        Args:
            cls: The parameters class that the hook expects.

        Returns:
            The same parameters object, typed as ``cls``.

        Raises:
            TypeError: If the parameters are not an instance of ``cls``.
        """
        if not isinstance(self.parameters, cls):
            raise TypeError(
                f"case {self.case_id!r}: this hook reads {cls.__name__}, "
                f"got {type(self.parameters).__name__}"
            )
        return self.parameters


def obstacle_characteristic_radius(obstacle: BaseObstacle, cell_size: float) -> float:
    """
    Return the radius of an obstacle in the case's length units.

    The radius is :attr:`~neurde.obstacles.geometry.BaseObstacle.characteristic_radius`.
    That is the ``radius`` of a ``Cylinder``, half the ``chord`` of an ``Airfoil``, so
    that twice the radius is the chord, and for another obstacle half the larger of the
    x and y extents of the bounding box of its solid mask. A geometry is in cells, and a
    reference length is in the case's length units. Hence the function multiplies by
    ``cell_size``.

    Args:
        obstacle: The obstacle. It needs a radius of its own or a non-empty mask.
        cell_size: The length of one cell, in the case's length units.

    Returns:
        The radius, in the case's length units.

    Raises:
        ValueError: If the obstacle has no radius of its own and an empty mask.
    """  # noqa: DOC502
    return obstacle.characteristic_radius * cell_size


def obstacle_transverse_length(obstacle: BaseObstacle, cell_size: float) -> float:
    """
    Return the smallest in-plane extent of a solid mask, in the case's length units.

    The engines and scramjet cases use it as the length of their Reynolds number. The
    in-plane extent is the extent of the bounding box in the first two axes.

    Args:
        obstacle: The obstacle. Its mask must be non-empty.
        cell_size: The length of one cell, in the case's length units.

    Returns:
        The smallest extent, in the case's length units.

    Raises:
        ValueError: If the obstacle has no mask or an empty mask.
    """
    mask = obstacle.mask
    if mask is None or not bool(mask.any()):
        raise ValueError("Obstacle mask is empty; cannot infer transverse length")
    nz = torch.nonzero(mask, as_tuple=False)
    extents = [
        float((nz[:, d].max() - nz[:, d].min() + 1).item())
        for d in range(min(2, nz.shape[1]))
    ]
    return min(extents) * cell_size


def freestream_length_from_obstacles(
    obstacles: Sequence[BaseObstacle] | None,
    cell_size: float,
    *,
    policy: str = "first_diameter",
) -> float | None:
    """
    Return the reference length that the obstacles of a case give.

    The policy ``first_diameter`` gives the diameter of the first obstacle. The function
    does not catch the ``ValueError`` of ``obstacle_characteristic_radius`` under it. The
    policy ``min_transverse`` gives the smallest transverse length of the obstacles, and
    it skips an obstacle that has an empty mask.

    Args:
        obstacles: The obstacles of the case. ``None`` or an empty sequence means none.
        cell_size: The length of one cell, in the case's length units.
        policy: ``first_diameter`` or ``min_transverse``. Any other value acts as
            ``first_diameter``.

    Returns:
        The length, in the case's length units. ``None`` if there is no obstacle, or if
        the policy ``min_transverse`` finds no length.
    """
    if not obstacles:
        return None
    if policy == "min_transverse":
        lengths = []
        for obs in obstacles:
            try:
                lengths.append(obstacle_transverse_length(obs, cell_size))
            except ValueError:
                continue
        return None if not lengths else min(lengths)
    return 2.0 * obstacle_characteristic_radius(obstacles[0], cell_size)


def inline_freestream[CaseParametersT: BaseModel](
    parameters: CaseParametersT,
    obstacles: Sequence[BaseObstacle],
    domain_lengths: Sequence[float] | None,
    cell_size: float,
    *,
    length_policy: str,
    logger: NeurdeProcessLog,
) -> CaseParametersT:
    """
    Close the Mach and Reynolds transport when ``mach`` is authored.

    The reference length is ``reference.length`` when authored. Otherwise it is what the
    obstacles give by ``length_policy``, which is the ``freestream_length`` of the case.
    If neither gives one and the viscosity still has to be derived, the first length of
    the domain is used. The viscosity has to be derived when the Reynolds number is
    authored and no viscosity is. The logger states which of the three the function used.
    ``complete_parameters`` calls it.

    Args:
        parameters: The authored parameters of the case.
        obstacles: The obstacles of the case.
        domain_lengths: The lengths of the domain, in the case's length units. ``None``
            or an empty sequence means that none is available.
        cell_size: The length of one cell, in the case's length units.
        length_policy: The ``freestream_length`` policy that picks the obstacle length.
        logger: The process log that receives the source of the length.

    Returns:
        The parameters with the transport closed. The function returns ``parameters``
        unchanged if ``mach`` is not authored, or if the ``reference`` has no
        ``temperature`` field.
    """
    mach = getattr(parameters, "mach", None)
    if mach is None:
        return parameters
    reference = getattr(parameters, "reference", None)
    if reference is not None and "temperature" not in type(reference).model_fields:
        return parameters
    length = None
    source = "reference.length"
    if reference is not None and getattr(reference, "length", None) is not None:
        length = float(reference.length)
    if length is None:
        length = freestream_length_from_obstacles(
            obstacles, cell_size, policy=length_policy
        )
        source = f"the obstacles (freestream_length: {length_policy})"
    viscosity_to_derive = (
        getattr(parameters, "reynolds", None) is not None
        and getattr(parameters, "dynamic_viscosity", None) is None
        and getattr(parameters, "kinematic_viscosity", None) is None
    )
    if length is None and viscosity_to_derive and domain_lengths:
        length = domain_lengths[0]
        source = "the domain length (no reference length or obstacle to take one from)"
    if length is not None:
        logger.info(f"the Reynolds number is measured on {source}, {length:.6g}")
        parameters = with_reference_length(parameters, length)
    hold = resolve_freestream_hold(
        {"freestream_hold": getattr(parameters, "freestream_hold", None)}
    )
    return apply_freestream_closure(parameters, hold=hold)


def parameters_hook(run_cfg: SolverRunConfig) -> ParametersHookFn | None:
    """
    Return the ``parameters_calculator`` of a case.

    It is the ``parameters`` hook that the initializer of the case registers
    (:mod:`neurde.initialization.hooks`). A case with no ``group`` is not one of
    ``simulations/``. It has no group module and so no hook.

    Args:
        run_cfg: The solver config of the run.

    Returns:
        The hook, or ``None`` if the case has none.
    """
    if not run_cfg.simulation.group:
        return None
    from neurde.initialization.hooks import load_parameters_calculator

    return load_parameters_calculator(str(run_cfg.simulation_name))


def complete_parameters(
    physics_cls: type[BasePhysics[Any]],
    parameters: BaseModel | None,
    *,
    grid: SpatialGrid,
    obstacles: CaseObstacles | None = None,
    initial_conditions: Mapping[str, Any],
    case_hook: ParametersHookFn | None,
    case_id: str,
    members: int,
    numeric: Numeric,
    logger: NeurdeProcessLog,
) -> BaseParameters:
    """
    Complete the physics parameters of a run, or fail with an error that names the gap.

    The function fills what the case left implicit from what it did author. It takes
    these steps in order:

    1. It sets the physics dimension, which the grid states.
    2. It closes the freestream. A Mach number, a Reynolds number and a reference length
       give the speed and the viscosity. The length is ``reference.length``, else what
       the obstacles give, else that of the domain.
    3. It runs the ``parameters_calculator`` hook of the case.
    4. It calls :meth:`~neurde.config.physics.base.BaseParameters.validate_compose_closed`.
    5. It adds what the physics itself adds, with
       :meth:`~neurde.physics_schemes.base.physics.BasePhysics.finish_parameters`.

    The context builder calls it before anything is built from the parameters.

    Args:
        physics_cls: The physics class. It must be registered.
        parameters: The authored ``physics.parameters`` of the case.
        grid: The grid of the run. Its ``lengths`` and ``dx`` give the lengths, and its
            ``physical_dimension`` is the physics dimension.
        obstacles: The obstacles of the case. ``None`` for a model with no case behind
            it, which has none.
        initial_conditions: The ``initial_conditions`` block of the case.
        case_hook: The ``parameters`` hook of the case. ``None`` means that there is none.
        case_id: The id of the case, for the hook and for messages.
        members: The realizations of the run (``N_simulations``).
        numeric: The numeric of the run. The hook receives its device and dtype.
        logger: The process log of the run.

    Returns:
        The complete parameters.

    Raises:
        ValueError: If ``parameters`` is ``None``.
        TypeError: If ``parameters`` is not a ``BaseParameters``. The same error follows
            if the hook returns an object that is not one.
    """
    from neurde.config.physics.base import BaseParameters
    from neurde.obstacles.case_obstacles import NO_OBSTACLES

    if obstacles is None:
        obstacles = NO_OBSTACLES
    if parameters is None:
        raise ValueError(
            f"{physics_cls.__name__} requires physics.parameters on the case."
        )
    if not isinstance(parameters, BaseParameters):
        raise TypeError(
            f"{physics_cls.__name__}.complete_parameters expected BaseParameters, "
            f"got {type(parameters).__name__}."
        )
    param_cls = type(parameters)
    completed = parameters.model_copy(update={"dimension": grid.physical_dimension})
    completed = inline_freestream(
        completed,
        obstacles.link_walls,
        grid.lengths,
        grid.dx,
        length_policy=getattr(completed, "freestream_length", None) or "first_diameter",
        logger=logger,
    )
    if case_hook is not None:
        physics_type = physics_cls.registered_name
        assert physics_type is not None
        replacement = case_hook(
            ParametersHookContext(
                case_id=case_id,
                parameters=completed,
                obstacles=obstacles,
                initial_conditions=initial_conditions,
                physics_type=physics_type,
                grid=grid,
                members=members,
                device=numeric.device,
                dtype=numeric.dtype,
                logger=logger,
            )
        )
        if replacement is not None:
            if not isinstance(replacement, BaseParameters):
                raise TypeError(
                    f"a parameters hook must return {param_cls.__name__}, "
                    f"got {type(replacement).__name__}"
                )
            completed = replacement
    closed = param_cls.validate_compose_closed(completed)
    return physics_cls.finish_parameters(closed, grid=grid, logger=logger)


def declare_physics_units(
    physics_cls: type[BasePhysics[Any]],
    units: Units,
    variables: Variables,
    *,
    components: int,
    physics_parameters: BasePhysicsParameters | None = None,
    initial_conditions: Mapping[str, Any] = NOTHING,
) -> None:
    """
    Add what a physics class introduces to the variables and the units.

    The physics contributes its variables, its quantities, its population units and the
    offsets that its references imply. Each contributor still declares into the context
    with ``NeurdeContext.declare``. This function is the declaration of the physics. A
    population carries the units of the moment that it reconstructs. The function copies
    the population entries from the entries of that moment after the own entries of the
    physics are in.

    Args:
        physics_cls: The physics class.
        units: The unit table that receives the quantities, the population units and the
            offsets.
        variables: The variable registry that receives the variables.
        components: The number of components of a vector field of the run
            (`SpatialGrid.components`).
        physics_parameters: The run's physics parameters. Pass them when the reference
            offsets of the run must merge, at the context build and the physics bind. Omit
            them for a schema-only table before parameters exist, such as
            :func:`~neurde.context.build.lattice_context`.
        initial_conditions: The initial conditions of the case. A physics takes an offset
            from the painted state.
    """
    conversion = units.conversion
    specs = physics_cls.variables(components)
    variables.declare(specs)
    units.declare(declared_dimensions(specs))
    units.declare(physics_cls.unit_dimensions(conversion.dim))
    units.share_entries(physics_cls.population_unit_entries(units, components))
    if physics_parameters is not None:
        units.set_offsets(
            physics_parameters.reference_offsets(
                units=units.system,
                initial_conditions=initial_conditions,
                conversion=conversion,
            )
        )

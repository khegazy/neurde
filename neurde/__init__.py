# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Build a solver or one learned model with ``build_solver`` and ``get_model``.

``build_solver`` returns the solver of a run, which also rolls the run out. ``get_model`` returns one
learned component trained on its own, a learned closure or a collision. Compiling a
built model is :mod:`neurde.solver.compile`. The factories sit in the package root
because ``neurde.public`` lists them as the public way to build a run.

Both functions import their heavy dependencies (``torch``, the physics registries and
the solver factories) inside the function. A lightweight command such as
``python -m neurde.runtime.slurm.validate`` then does not pay the start-up cost of torch.
"""

from __future__ import annotations

from collections.abc import Mapping
from importlib import metadata as _metadata
from typing import TYPE_CHECKING, Any, Literal, overload

from neurde.checkpoints.site import NO_CHECKPOINTS, CheckpointSite

if TYPE_CHECKING:
    import torch
    import torch.nn as nn
    from torch.nn.parallel import DistributedDataParallel

    from neurde.config.common.discretization import DiscretizationConfig
    from neurde.config.components.plots import PlotsConfig
    from neurde.config.components.training import ComponentTrainConfig
    from neurde.config.run_models import SolverRunConfig
    from neurde.context.context import NeurdeContext
    from neurde.context.reload import Reload
    from neurde.equilibrium_closures.base_equilibrium import BaseEquilibrium
    from neurde.logging import NeurdeProcessLog
    from neurde.obstacles.case_obstacles import CaseObstacles
    from neurde.runtime.distributed.layout import DomainDecomposition
    from neurde.runtime.distributed.process import ProcessConfig
    from neurde.solver.base.solver import BaseSolver
    from neurde.solver.lbm.collisions.common.base_collision import BaseCollision
    from neurde.utils.fs import PathLike

    type BuiltNeurdeModel = (
        BaseSolver | BaseEquilibrium[Any] | nn.ModuleDict | BaseCollision[Any]
    )
    type DistributedNeurdeModel = BuiltNeurdeModel | DistributedDataParallel

__all__ = ["__version__", "build_solver", "get_model"]

__version__ = _metadata.version("neurde")
"""
The installed distribution's version, from ``[project] version`` of ``pyproject.toml``.

The version is a `semantic version <https://semver.org>`_. Before 1.0, a minor release
can break the public API.
"""


def _build_run_context(
    run_cfg: SolverRunConfig,
    *,
    logger: NeurdeProcessLog,
    process_config: ProcessConfig,
    discretization: DiscretizationConfig | None,
    reload: Reload | None,
) -> tuple[NeurdeContext, CaseObstacles]:
    """
    Build the context and the obstacles of a run, once, for a model.

    The function performs stages 1 to 4 of the construction of a model. It does not
    check the run against the registries: compose does that
    (:func:`~neurde.runtime.run_checks.check_run_against_registries`), and a run that is
    built in Python without compose is the caller's to get right. The model lives on the device of ``process_config``, which is the one place where a
    run states its device.

    Args:
        run_cfg: The run config.
        logger: The process log that the build writes to.
        process_config: The process of the caller. Its device holds the model. Its
            ``domain_decomposition`` cuts the grid over the ranks. ``None`` there means
            one rank owns the whole grid.
        discretization: The grid that the model is built for. ``None`` takes the grid of
            the case.
        reload: What a reloaded dataset recorded. ``None`` for a run with no dataset.

    Returns:
        The context of the run, and the obstacles of the case on its grid.
    """
    from neurde.config.common.discretization import resolve_discretization
    from neurde.context.build import build_context
    from neurde.runtime.distributed.layout import DomainDecomposition
    from neurde.solver.compile import ensure_torch_runtime

    ensure_torch_runtime(run_cfg.precision.torch_dtype)
    context, obstacles = build_context(
        run_cfg,
        discretization=resolve_discretization(
            discretization or run_cfg.simulation.discretization
        ),
        device=process_config.device,
        domain_decomposition=(
            process_config.domain_decomposition or DomainDecomposition.disabled()
        ),
        reload=reload,
        logger=logger,
    )
    return context, obstacles


def build_solver(
    run_cfg: SolverRunConfig,
    *,
    logger: NeurdeProcessLog,
    process_config: ProcessConfig | None = None,
    discretization: DiscretizationConfig | None = None,
    reload: Reload | None = None,
    site: CheckpointSite = NO_CHECKPOINTS,
    plots_config: PlotsConfig | None = None,
    compile: bool = False,
) -> BaseSolver:
    """
    Build the solver of a run, which is also its host: it rolls the run out.

    The case names the solver in ``solver.type``, which is ``lbm``, ``finite_volume`` or
    ``surrogate``. Stages 1 to 4
    then happen once in ``build_context`` (see :func:`_build_run_context`). The solver
    is constructed on the result as stage 5, with every submodel, on the obstacles of
    the case. It seals the units table once they have all bound. A trainer that wants a data-parallel wrap does it itself
    (:func:`~neurde.runtime.distributed.ddp.wrap_ddp`). A case with a ``refinement`` also
    gets its fine patch built here, by a solver of the same family on the refined run.
    The patch is never rolled out by itself.

    Args:
        run_cfg: The run config.
        logger: The process log that the build writes to.
        process_config: The process of the caller. ``None`` takes a single process on
            the best device. ``single_process_config(device=...)`` names another device.
            Its ``domain_decomposition`` cuts the grid over the ranks. ``None`` there
            means one rank owns the whole grid.
        discretization: The grid that the solver is built for. ``None`` takes the
            grid of the case.
        reload: What a reloaded dataset recorded. ``None`` for a run with no dataset.
        site: Where the learned components keep their checkpoints, and what they record.
            The default keeps no files.
        plots_config: The plots config. ``None`` takes the default ``PlotsConfig``.
        compile: Whether to apply ``torch.compile`` to the built solver.

    Returns:
        The solver of the run.
    """
    from neurde.runtime.distributed.process import single_process_config
    from neurde.solver import get_solver_class
    from neurde.solver.compile import apply_model_compile
    from neurde.utils.device import get_device

    process_config = process_config or single_process_config(device=get_device())
    context, obstacles = _build_run_context(
        run_cfg,
        logger=logger,
        process_config=process_config,
        discretization=discretization,
        reload=reload,
    )
    solver = get_solver_class(run_cfg.simulation.solver).from_run(
        run_cfg,
        context=context,
        obstacles=obstacles,
        process_config=process_config,
        logger=logger,
        site=site,
        plots_config=plots_config,
    )
    if run_cfg.simulation.refinement is not None:
        # The patch is stepped by a solver of the same family on the run refined; it is
        # built the way any run is, and never rolled out by itself.
        patch = solver.refinement_patch(
            run_cfg.simulation.refinement,
            periodic_axes=run_cfg.simulation.boundary_conditions.periodic_axes,
        )
        fine = build_solver(
            solver.refined_run(run_cfg, patch),
            logger=logger,
            process_config=solver.process_config,
            compile=compile,
        )
        solver.refine(fine, patch)
    if compile:
        apply_model_compile(solver)
    return solver


@overload
def get_model(
    model_type: Literal["learned_closure"],
    run_cfg: SolverRunConfig,
    *,
    logger: NeurdeProcessLog,
    population: str,
    process_config: ProcessConfig | None = None,
    discretization: DiscretizationConfig | None = None,
    reload: Reload | None = None,
    site: CheckpointSite = NO_CHECKPOINTS,
    compile: bool = False,
) -> BaseEquilibrium[Any]: ...


@overload
def get_model(
    model_type: Literal["learned_closure"],
    run_cfg: SolverRunConfig,
    *,
    logger: NeurdeProcessLog,
    population: None = None,
    process_config: ProcessConfig | None = None,
    discretization: DiscretizationConfig | None = None,
    reload: Reload | None = None,
    site: CheckpointSite = NO_CHECKPOINTS,
    compile: bool = False,
) -> BaseEquilibrium[Any] | nn.ModuleDict: ...


@overload
def get_model(
    model_type: Literal["collision"],
    run_cfg: SolverRunConfig,
    *,
    logger: NeurdeProcessLog,
    population: str | None = None,
    process_config: ProcessConfig | None = None,
    discretization: DiscretizationConfig | None = None,
    reload: Reload | None = None,
    site: CheckpointSite = NO_CHECKPOINTS,
    compile: bool = False,
) -> BaseCollision[Any]: ...


@overload
def get_model(
    model_type: Literal["learned_closure", "collision"],
    run_cfg: SolverRunConfig,
    *,
    logger: NeurdeProcessLog,
    population: str | None = None,
    process_config: ProcessConfig | None = None,
    discretization: DiscretizationConfig | None = None,
    reload: Reload | None = None,
    site: CheckpointSite = NO_CHECKPOINTS,
    compile: bool = False,
) -> BaseEquilibrium[Any] | nn.ModuleDict | BaseCollision[Any]: ...


def get_model(
    model_type: Literal["learned_closure", "collision"],
    run_cfg: SolverRunConfig,
    *,
    logger: NeurdeProcessLog,
    population: str | None = None,
    process_config: ProcessConfig | None = None,
    discretization: DiscretizationConfig | None = None,
    reload: Reload | None = None,
    site: CheckpointSite = NO_CHECKPOINTS,
    compile: bool = False,
) -> BaseEquilibrium[Any] | nn.ModuleDict | BaseCollision[Any]:
    """
    Build one learned component of a run on its own.

    The component is the learned closures or the collision. The context is built as
    :func:`build_solver` builds it (:func:`_build_run_context`). A standalone
    component is its own solver, so this function seals the units table itself.

    Args:
        model_type: ``"learned_closure"`` for the closures, or ``"collision"`` for the
            run's collision (:attr:`~neurde.config.run_models.SolverRunConfig.collision`).
        run_cfg: The run config. For ``"learned_closure"`` it must list ``equilibrium_closures``.
        logger: The process log that the build writes to.
        population: For ``"learned_closure"``, the key in ``equilibrium_closures`` of the one
            closure to build. ``None`` builds every closure of the run. ``"collision"``
            ignores it.
        process_config: The process of the caller. ``None`` takes a single process on
            the best device. Its ``domain_decomposition`` cuts the grid over the ranks.
            ``None`` there means one rank owns the whole grid.
        discretization: The grid that the model is built for. ``None`` takes the grid of
            the case.
        reload: What a reloaded dataset recorded. ``None`` for a run with no dataset.
        site: Where the model keeps its checkpoints, and what it records. The default
            keeps no files.
        compile: Whether to apply ``torch.compile`` to the built model.

    Returns:
        The closure of ``population``, or the module dictionary of every closure when
        ``population`` is ``None``, or the collision.

    Raises:
        ValueError: If ``model_type`` is ``"learned_closure"`` and the run has no closures.
    """
    from neurde.runtime.distributed.process import single_process_config
    from neurde.solver.compile import apply_model_compile
    from neurde.utils.device import get_device

    case = run_cfg.simulation
    process_config = process_config or single_process_config(device=get_device())
    context, _ = _build_run_context(
        run_cfg,
        logger=logger,
        process_config=process_config,
        discretization=discretization,
        reload=reload,
    )

    model: BaseEquilibrium[Any] | nn.ModuleDict | BaseCollision[Any]
    if model_type == "learned_closure":
        from neurde.equilibrium_closures import get_equilibrium, get_equilibriums
        from neurde.lattice import get_lattice
        from neurde.physics_schemes import get_physics
        from neurde.physics_schemes.registry import solver_family_of
        from neurde.porous.physics import porous_family

        if run_cfg.equilibrium_closures is None:
            raise ValueError(
                "get_model('learned_closure') requires closures in the run"
            )
        # The moment methods of the renormalizations are the physics', in the variant
        # that the solver of this run would build.
        physics = get_physics(
            case.physics,
            lattice=get_lattice(case.lattice, context.numeric, logger=logger),
            context=context,
            solver_family=solver_family_of(case.solver.type),
            logger=logger,
            variant=None if context.grid.porous_medium is None else porous_family,
        )
        if population is None:
            model = get_equilibriums(
                equilibrium_configs=run_cfg.equilibrium_closures,
                lattice_config=case.lattice,
                context=context,
                logger=logger,
                site=site,
                physics=physics,
            )
        else:
            model = get_equilibrium(
                run_cfg.equilibrium_closures[population],
                population,
                case.lattice,
                context=context,
                logger=logger,
                site=site,
                physics=physics,
            )
    else:
        from neurde.lattice import get_lattice
        from neurde.solver.lbm.collisions import get_collision

        if run_cfg.collision is None:
            raise ValueError("get_model('collision') requires a collision in the run")
        # A collision alone has no solver to share a lattice with: the one it measures
        # on is that of the mass population.
        lattice = get_lattice(case.lattice, context.numeric, logger=logger)
        model = get_collision(
            run_cfg.collision,
            context=context,
            logger=logger,
            lattices={context.physics_cls.populations.mass_label: lattice},
            lattice_config=case.lattice,
            site=site,
        )
    context.seal()
    if compile:
        apply_model_compile(model)
    return model

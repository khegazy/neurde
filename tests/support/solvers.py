# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Live solvers for tests: one construction path from a composed run to a real stack.

``solver_for`` caches by case and overrides so a module's tests share one build;
anything that steps or mutates takes ``fresh_solver_for`` instead.
"""

from __future__ import annotations

import sys
import types
from collections.abc import Callable, Generator, Mapping
from contextlib import contextmanager
from functools import cache
from typing import Any

import neurde
import torch
from neurde import get_model
from neurde.checkpoints.site import NO_CHECKPOINTS, CheckpointSite
from neurde.config.collisions.common.base_collision import CollisionConfigBase
from neurde.config.common.discretization import (
    DiscretizationConfig,
    resolve_discretization,
)
from neurde.config.run_models import SolverRunConfig
from neurde.context.reload import Reload
from neurde.equilibrium_closures.base_equilibrium import BaseEquilibrium
from neurde.equilibrium_closures.learned.equilibrium import LearnedEquilibrium
from neurde.fields import Fields
from neurde.initialization.context import InitializeResult
from neurde.initialization.loader import run_initialize
from neurde.lattice import Lattice
from neurde.logging import NeurdeProcessLog
from neurde.logging.trackers.base import ExperimentTracker
from neurde.physics_schemes.compressible_fluids.physics import CompressibleFluids
from neurde.runtime.distributed.layout import DomainDecomposition
from neurde.runtime.distributed.process import (
    make_process_config,
    single_process_config,
)
from neurde.simulation.access import kinetic_solver_of
from neurde.simulation.clock import advance_clock
from neurde.simulation.rollout_results import forecast_on
from neurde.solver.base import BaseSolver
from neurde.solver.lbm.collisions import get_collision
from neurde.solver.lbm.collisions.common.base_collision import BaseCollision
from neurde.solver.lbm.collisions.common.learned_collision import LearnedCollision
from neurde.solver.lbm.collisions.entropic.entropic import EntropicBGK
from neurde.units.validation import ValidationReport
from neurde.utils.tensor import default_dtype
from tests.support.assertions import narrow
from tests.support.cases import UNIT_VARIANTS, compose_case
from tests.support.contexts import grid_config, grid_context

CPU = torch.device("cpu")


def build_solver(
    run_cfg: SolverRunConfig,
    *,
    reload: Reload | None = None,
    domain: DomainDecomposition | None = None,
    world_size: int = 1,
    logger: NeurdeProcessLog | None = None,
    device: torch.device = CPU,
    site: CheckpointSite = NO_CHECKPOINTS,
) -> tuple[BaseSolver, DiscretizationConfig]:
    """
    The solver and discretization for a composed run, single process, in eval mode, on
    *device* (CPU unless a ``gpu`` test asks for another) in the run's precision.

    A decomposed build (*domain*, this rank's slice of a decomposed grid:
    `tests.support.contexts.sharded_domain`) needs a process group: open
    `tests.support.externals.single_rank_process_group` around it. A *domain* alone
    builds a solver that believes it is the only process, which is what a test of the
    halo and the window wants. A test run under ``mpirun`` passes the job's
    *world_size* too: the solver then takes the multi-rank paths of the initializers
    (the rank is the *domain*'s). *logger* is what the
    solver says things to (silent by default): a test of what a run reports hands it a
    real ``NeurdeProcessLog`` and reads the records with ``caplog``. *site* is where
    the solver and its learned components keep their checkpoints and how
    (:class:`~neurde.checkpoints.site.CheckpointSite`, default: they keep none).
    """
    discretization = resolve_discretization(run_cfg.simulation.discretization)
    solver = neurde.build_solver(
        run_cfg,
        discretization=discretization,
        reload=reload,
        site=site,
        compile=False,
        process_config=make_process_config(
            device=device,
            rank=domain.rank if domain is not None and world_size > 1 else 0,
            world_size=world_size,
            is_distributed=world_size > 1,
            domain_decomposition=domain,
        ),
        logger=logger or NeurdeProcessLog.null("tests.support"),
    )
    solver.eval()
    return solver, discretization


def build_finite_volume(
    run_cfg: SolverRunConfig, *, device: torch.device = CPU
) -> BaseSolver:
    """Finite-volume solver for a composed run, on CPU unless *device*: built as every family
    is."""
    return build_solver(run_cfg, device=device)[0]


@cache
def solver_for(
    case: str,
    *overrides: str,
    domain: DomainDecomposition | None = None,
    variant: str | None = None,
) -> BaseSolver:
    """
    A built solver for *case*, shared by every caller with the same overrides.

    Read from it; do not step or mutate it. The host dispatches on the composed
    ``solver.type``, so LBM and finite-volume cases take the same door. *domain* builds the LBM
    solver on one slice of a decomposed grid (a keyword, not an override string); take
    `fresh_solver_for` inside the process group that build needs. *variant* names a
    unit system of `tests.support.cases.UNIT_VARIANTS` (``"SI"``, ``"SI_scaled"``, ...)
    the case is composed in; the case's own units when ``None``.
    """
    return fresh_solver_for(case, *overrides, domain=domain, variant=variant)


def compressible_physics(solver: BaseSolver) -> CompressibleFluids:
    """The compressible physics of *solver*, built from a compressible case."""
    return CompressibleFluids.require(
        kinetic_solver_of(solver).physics, reader="the test"
    )


def fresh_solver_for(
    case: str,
    *overrides: str,
    domain: DomainDecomposition | None = None,
    world_size: int = 1,
    logger: NeurdeProcessLog | None = None,
    variant: str | None = None,
) -> BaseSolver:
    """
    A private build of *case*, for a test that steps or mutates its solver.

    *domain*, *world_size* and *logger* are as for `build_solver` (an LBM build); *variant* is as for
    `solver_for`.
    """
    unit_overrides = UNIT_VARIANTS[variant] if variant is not None else ()
    run_cfg = compose_case(case, (*unit_overrides, *overrides))
    if run_cfg.simulation.solver.type == "finite_volume":
        return build_finite_volume(run_cfg)
    return build_solver(run_cfg, domain=domain, world_size=world_size, logger=logger)[0]


@contextmanager
def solver_units(solver: BaseSolver) -> Generator[None, None, None]:
    """
    The context and the derived values of *solver*, in the solver's units.

    For a test that reads lattice-frame parameters outside a rollout: the context
    moves, then the solver's derived values, and both come back on exit.
    """
    moved = solver.context.to_solver_units()
    kinetic_solver_of(solver).enter_solver_units()
    try:
        yield
    finally:
        kinetic_solver_of(solver).leave_solver_units()
        if moved:
            solver.context.to_case_units()


def recorded(
    forecast: Fields,
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    """The populations and the observables a rollout recorded, detached."""
    populations, observables = forecast_on(forecast)
    return (
        {name: value.detach() for name, value in populations.items()},
        {name: value.detach() for name, value in observables.items()},
    )


def rollout_populations_and_observables(
    solver: BaseSolver,
    observables: Mapping[str, torch.Tensor],
    *,
    steps: int,
    resume_simulation: bool = False,
    equilibrium_start: bool = False,
    record_observables: list[str] | None = None,
    record_mesoscopic: list[str] | None = None,
    experiment_tracker: ExperimentTracker | None = None,
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    """
    *solver* rolled out for *steps* steps from macroscopic *observables* in case
    units: the recorded populations and the recorded observables, each indexed ``(batch,
    channel, time, *spatial)``.

    The observables are converted to the solver's units, the carrier is built and its
    populations seeded from them (at equilibrium when *equilibrium_start*).
    *record_observables* and *record_mesoscopic* are the recorder's allowlists
    (everything by default). *experiment_tracker* receives the rollout's scalars. The
    solver is stepped: build it with `fresh_solver_for`
    or `build_solver`. A rollout that diverges does not raise:
    ``solver.rollout_stats.stop_reason`` says why it stopped.
    """
    solver = kinetic_solver_of(solver)
    with torch.no_grad():
        fields = solver.make_fields(
            observables=solver.to_solver_units(dict(observables)), units="lattice"
        )
        fields = solver.seed_populations_from_observables(
            fields, settle=not equilibrium_start
        )
        forecast = solver(
            fields,
            pred_length=steps,
            save_results=False,
            record_forecast=True,
            resume_simulation=resume_simulation,
            record_observables=record_observables,
            record_mesoscopic=record_mesoscopic,
            experiment_tracker=experiment_tracker,
        )
        return recorded(forecast)


def rollout_from_observables(
    solver: BaseSolver,
    observables: Mapping[str, torch.Tensor],
    *,
    steps: int,
    resume_simulation: bool = False,
    equilibrium_start: bool = False,
    record_observables: list[str] | None = None,
    record_mesoscopic: list[str] | None = None,
    experiment_tracker: ExperimentTracker | None = None,
) -> dict[str, torch.Tensor]:
    """The recorded observables of `rollout_populations_and_observables`, without the
    populations."""
    return rollout_populations_and_observables(
        solver,
        observables,
        steps=steps,
        resume_simulation=resume_simulation,
        equilibrium_start=equilibrium_start,
        record_observables=record_observables,
        record_mesoscopic=record_mesoscopic,
        experiment_tracker=experiment_tracker,
    )[1]


@contextmanager
def solver_default_dtype(solver: BaseSolver) -> Generator[None, None, None]:
    """
    The torch default dtype set to *solver*'s precision, as the simulate driver sets it.

    A case's initializer builds its tensors with the default dtype, so a float64 solver
    fed by one needs the default to match; restored on exit.
    """
    with default_dtype(solver.numeric.dtype):
        yield


def case_start(
    solver: BaseSolver, initial: InitializeResult, *, equilibrium_start: bool
) -> Fields:
    """
    The carrier a rollout of *solver* starts from, for the result of the case's
    initializer.

    An observable-only carrier is seeded inside the rollout (the consistent
    initialization). With *equilibrium_start* it is seeded here on the equilibrium of
    its observables, and the rollout leaves it as it is.
    """
    if not equilibrium_start:
        return initial.fields
    return kinetic_solver_of(solver).seed_populations_from_observables(
        initial.fields,
        population_corrector=initial.population_corrector,
        settle=False,
    )


def rollout_from_case_initialize(
    solver: BaseSolver,
    run_cfg: SolverRunConfig,
    discretization: DiscretizationConfig,
    *,
    steps: int,
    equilibrium_start: bool = False,
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    """
    *solver* rolled out for *steps* steps from the case's own initializer: the recorded
    populations and the recorded observables (case units), detached.

    The seed steps the solver too. A test that counts or records what the steps do asks for
    *equilibrium_start*.

    The initializer hands over the carrier and, for an analytic start, the population
    corrector. For a kinetic solver (`steps_from_case_initialize` steps any family). The solver is stepped:
    build it with `fresh_solver_for` or `build_solver`.
    """
    with torch.no_grad(), solver_default_dtype(solver):
        initial = run_initialize(kinetic_solver_of(solver), run_cfg, discretization)
        forecast = solver(
            case_start(solver, initial, equilibrium_start=equilibrium_start),
            population_corrector=initial.population_corrector,
            pred_length=steps,
            save_results=False,
            record_forecast=True,
        )
        return recorded(forecast)


def steps_from_case_initialize(
    solver: BaseSolver,
    run_cfg: SolverRunConfig,
    discretization: DiscretizationConfig,
    *,
    steps: int,
    equilibrium_start: bool = False,
) -> int:
    """
    The number of accepted steps *solver* took, stepped *steps* from the case's own
    initializer, whatever its solver returns.

    An observable-only start is seeded inside the call. The seed steps the solver too, so a test
    that counts what the steps do asks for *equilibrium_start*.

    `rollout_from_case_initialize` is the one that hands the recorded results back,
    for a solver whose rollout records them in that form; this one is for the test
    that asks only whether the case steps.
    """
    with torch.no_grad(), solver_default_dtype(solver):
        initial = run_initialize(kinetic_solver_of(solver), run_cfg, discretization)
        solver(
            case_start(solver, initial, equilibrium_start=equilibrium_start),
            population_corrector=initial.population_corrector,
            pred_length=steps,
            save_results=False,
        )
    return solver.rollout_stats.accepted_steps


def startup_validation_report(solver: BaseSolver) -> ValidationReport | None:
    """
    The startup-validation report *solver* recorded when it was built, or ``None``.

    ``None`` when validation is off. The host keeps it as an attribute for its tracker
    attachment; a test of what validation found reads it here, so the one private read
    lives in one documented place.
    """
    return solver.normalization_report


def rollout_clock(
    solver: BaseSolver, *, accepted_steps: int, start_index: int = 0
) -> Fields:
    """
    The carrier's clock after *accepted_steps* steps of a rollout *solver* began.

    The rollout's entry (the clock started at *start_index*, as a resumed run would),
    then the host's advance and the solver's derived channels once per accepted
    step: the observables the recorder would write, without stepping a population.
    """
    solver = kinetic_solver_of(solver)
    observables = {"time_index": start_index} if start_index else {}
    fields = Fields.build(catalog=None, observables=observables)
    solver.ensure_rollout_time_observables(fields)
    for _ in range(accepted_steps):
        advance_clock(fields.observables)
        solver.derive_time_channels(fields)
    return fields


def resume_index(
    solver: BaseSolver, observables: Mapping[str, Any], *, dt: float = 1.0
) -> int | torch.Tensor:
    """The step count a rollout resumed from *observables* starts at, per its solver
    (one per sample when the samples of a batch start apart)."""
    return kinetic_solver_of(solver)._resolve_rollout_t0_index(observables, dt=dt)


def learned_equilibrium_for(
    case: str,
    *overrides: str,
    population: str,
    grid: tuple[int, int] = (4, 4),
    task: str = "train_closure",
) -> LearnedEquilibrium:
    """`learned_closure_for` for a case whose closure is learned: the model with its trained
    members (``method``, ``checkpoints``)."""
    return narrow(
        learned_closure_for(
            case, *overrides, population=population, grid=grid, task=task
        ),
        LearnedEquilibrium,
    )


def learned_closure_for(
    case: str,
    *overrides: str,
    population: str,
    grid: tuple[int, int] = (4, 4),
    task: str = "train_closure",
) -> BaseEquilibrium[Any]:
    """
    The standalone equilibrium of *population* that *case* configures for *task*, built
    by `get_model` on a small *grid*.

    A ``train_closure`` task lays the model's learned closure over the case's numeric one, so
    this is how a learned closure is reached from a composed case; ``simulate`` gives the
    numeric one. The model reads the physics' own parameters, as a finetune run does.
    """
    run_cfg = compose_case(
        case, (*overrides, f"task.population={population}"), task=task
    )
    return get_model(
        "learned_closure",
        run_cfg,
        population=population,
        process_config=single_process_config(device="cpu"),
        discretization=grid_config(grid),
        logger=NeurdeProcessLog.null("tests.support.learned_closure"),
    )


def collision_for(
    config: CollisionConfigBase, lattices: Mapping[str, Lattice] | None = None
) -> BaseCollision[Any]:
    """The collision of *config*, built alone in a fresh lattice-unit context
    (:func:`~tests.support.contexts.grid_context`), with the velocity sets *lattices*."""
    return get_collision(
        config,
        context=grid_context((4, 4)),
        logger=NeurdeProcessLog.null("tests.support.collision"),
        lattices=lattices,
    )


def standalone_collision_for(
    case: str,
    *overrides: str,
    grid: tuple[int, int] = (4, 4),
    task: str = "train_collision",
) -> BaseCollision[Any]:
    """The collision *case* configures for *task*, built alone by `get_model` on a
    small *grid*, as a collision task builds it."""
    run_cfg = compose_case(case, overrides, task=task)
    return get_model(
        "collision",
        run_cfg,
        process_config=single_process_config(device="cpu"),
        discretization=grid_config(grid),
        logger=NeurdeProcessLog.null("tests.support.collision"),
    )


def learned_entropic_for(
    case: str,
    *overrides: str,
    grid: tuple[int, int] = (4, 4),
    task: str = "train_collision",
) -> LearnedCollision[Any]:
    """:func:`standalone_collision_for` of a case whose collision is a learned
    entropic one."""
    model = standalone_collision_for(case, *overrides, grid=grid, task=task)
    assert isinstance(model, LearnedCollision)
    assert isinstance(model, EntropicBGK)
    return model


def flow_literal(value: object) -> str:
    """*value* in Hydra's flow syntax, for the right-hand side of an override."""
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (list, tuple)):
        return "[" + ",".join(flow_literal(item) for item in value) + "]"
    if isinstance(value, dict):
        return "{" + ",".join(f"{k}: {flow_literal(v)}" for k, v in value.items()) + "}"
    return str(value)


def learned_entropic_overrides(method: str, **params: object) -> tuple[str, ...]:
    """
    Overrides that make the model's collision the learned entropic *method*.

    The block reads ``F`` plus density and velocity unless *params* says otherwise;
    *params* are the architecture's own fields (widths, depth, heads, ``alpha_min`` ...).
    """
    block: dict[str, object] = {
        "type": "entropic",
        "method": method,
        "input_dists": ["F"],
        "input_observables": ["density", "velocity"],
        **params,
    }
    body = ",".join(f"{key}: {flow_literal(val)}" for key, val in block.items())
    return ("~model.collision", f"+model.collision={{{body}}}")


def solver_unit_moves(forward: Callable[[], object]) -> int:
    """
    How many times *forward* moves a context into solver units.

    The conversion of the parameters into the solver's units is the context's own
    bracket (`NeurdeContext.to_solver_units`, which says whether it moved them); a rollout
    is meant to open it once for the whole loop. The count is observed from outside, with
    a profile hook that watches the method return ``True``: nothing is patched, the real
    method runs untouched.
    """
    from neurde.context.context import NeurdeContext

    target = NeurdeContext.to_solver_units.__code__
    moves = 0

    def observe(frame: types.FrameType, event: str, arg: object) -> None:
        nonlocal moves
        if event == "return" and frame.f_code is target and arg is True:
            moves += 1

    previous = sys.getprofile()
    sys.setprofile(observe)
    try:
        forward()
    finally:
        sys.setprofile(previous)
    return moves


def unit_states_until_a_rollout_fails(solver: BaseSolver) -> tuple[list[bool], bool]:
    """
    Whether the context was in solver units at each grid-state refresh of a rollout that
    dies, and whether it still was after the rollout died.

    A rollout is handed a carrier with no observables, so it fails once it reaches the
    state: after the context has moved into the solver's units and the solver has
    refreshed its grid state. The refresh is observed through a passthrough wrapper (the
    real method still runs) that is removed again; *solver* is mutated, so build it with
    `fresh_solver_for`.
    """
    solver = kinetic_solver_of(solver)
    context = solver.context
    refreshed_in_solver_units: list[bool] = []
    real = solver.refresh_spatial

    def observing(*args: Any, **kwargs: Any) -> Any:
        refreshed_in_solver_units.append(context.in_solver_units)
        return real(*args, **kwargs)

    solver.refresh_spatial = observing
    try:
        try:
            solver(Fields.empty(), pred_length=1, save_results=False)
        except KeyError:
            pass
        else:
            raise AssertionError(
                "the rollout was expected to fail on the empty carrier"
            )
    finally:
        del solver.refresh_spatial
    return refreshed_in_solver_units, context.in_solver_units


def surrogate_for(case: str, *overrides: str, model: str) -> BaseSolver:
    """
    The hosted surrogate solver *case* composes for ``train_surrogate`` with *model*.

    ``model`` is the surrogate group (``"fno"``, ``"block_cnn"``); the surrogate's own
    settings are overrides (``"++surrogate.hidden_channels=8"``). Built by `build_solver`
    on the CPU from the case's discretization as the training entry builds it; a build,
    not a trained model, so it is private to the caller.
    """
    run_cfg = compose_case(
        case,
        ("solver=surrogate", f"surrogate={model}", *overrides),
        task="train_surrogate",
    )
    return neurde.build_solver(
        run_cfg,
        process_config=single_process_config(device="cpu"),
        logger=NeurdeProcessLog.null("tests.support.surrogate"),
        discretization=run_cfg.simulation.discretization,
    )

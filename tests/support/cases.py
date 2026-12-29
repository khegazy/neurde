# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Composed cases: the one way a test turns a case name into a run config.

Every compose here is a deterministic single-process CPU run with no tracker, no
compile and no results on disk; a test states only what it changes. Case names
that several suites share are constants, so a renamed case breaks one line.
"""

from __future__ import annotations

import atexit
import shutil
import tempfile
from collections.abc import Mapping, Sequence
from functools import cache
from pathlib import Path
from typing import Any

from neurde.config.common.boundary_conditions import BoundaryConditions
from neurde.config.common.discretization import DiscretizationConfig
from neurde.config.common.sources import MultipoleSourceConfig
from neurde.config.common.units import UnitsConfig
from neurde.config.components.drivers import SOURCES_PREFIX, collect_source_drivers
from neurde.config.components.forcing import MultipoleSourcesForcingTermConfig
from neurde.config.components.initial_conditions import CaseInitialConditions
from neurde.config.components.learned_closure import LearnedClosure
from neurde.config.components.physics import PhysicsConfig
from neurde.config.components.solver import SolverConfigBase
from neurde.config.components.training import LossTerm
from neurde.config.physics.base import BaseParameters
from neurde.config.physics.compressible_fluids import CompressibleFluidsParameters
from neurde.config.project import case_group, load_group_module
from neurde.config.run_models import NeurdeRunConfig
from neurde.config.task_models import (
    CoarseGrainTaskConfig,
    EvalTaskConfig,
    TrainTaskConfig,
)
from neurde.initialization.loader import InitializeFn, load_initialize
from neurde.io.dataset.index import CONFIG_FILENAME
from neurde.io.dataset.layout import full_tier_rollout_path
from neurde.io.dataset.manifest import FULL_TIER, publish_slot, simulation_complete
from neurde.io.dataset.paths import simulation_dir
from neurde.physics_schemes.base.physics import BasePhysics
from neurde.physics_schemes.registry import PHYSICS_REGISTRY
from neurde.runtime.hydra.compose import compose_cfg, compose_run_config
from neurde.runtime.hydra.optimal_grid import MARKER_KEY
from neurde.runtime.hydra.overrides import sets_simulation
from neurde.runtime.hydra.simulate_save_config import simulate_save_config
from omegaconf import DictConfig, OmegaConf
from tests.support.assertions import present
from tests.support.units import all_scale_factors

MINIMAL_LBM_CASES = (
    "testing/minimal",
    "testing/minimal_compressible",
    "testing/minimal_weakly",
    "testing/minimal_swe",
    "testing/minimal_mhd",
    "testing/minimal_compressible_mhd",
)
MINIMAL_DRIVEN_CASES = ("motion/cylinder_radius_ramp",)
MINIMAL_FINITE_VOLUME_CASE = "testing/finite_volume_raw_sod"

SI_SCALED_CELL = 0.01
SI_SCALED_STEP = 0.002

UNIT_VARIANTS: dict[str, tuple[str, ...]] = {
    "SI": ("++units=SI",),
    "CGS": ("++units=CGS",),
    "lattice": ("++units=lattice",),
    "SI_scaled": (
        "++units.system=SI",
        "++units.characteristic_scales.density=1.2",
        "++units.characteristic_scales.temperature=300.0",
        f"++discretization.spatial.resolution={SI_SCALED_CELL}",
        f"++discretization.temporal.resolution={SI_SCALED_STEP}",
    ),
}

#: `motion/cylinder_radius_ramp` stated in the scaled-SI system's length units: a cell is
#: 0.01, so the radius 12 cells is 0.12, and
#: the ramp from 12 to 20 cells is 0.12 to 0.20.
RADIUS_RAMP_IN_LENGTHS = (
    *UNIT_VARIANTS["SI_scaled"],
    "obstacles.0.center={cell:[100,100]}",
    "obstacles.0.radius=0.12",
    "~obstacles.0.drive",
    "++runtime_control.tracks.obstacle_radius={type: linear, time: accepted_step, "
    "t0: 0, t1: 400, y0: 0.12, y1: 0.2}",
    "++runtime_control.bindings=[{target: geometry.body.params.radius, "
    "track: obstacle_radius}]",
)

TRAINING_TASKS = frozenset({"train_closure", "train_collision", "train_solver"})

CPU_OVERRIDES = (
    "launch=local",
    "launch.device=cpu",
    "launch.compile=false",
    "launch.tracker.enabled=false",
    "io.save_results=false",
    "runtime_logging.every_n=0",
)
"""What every test compose adds: deterministic, single process, nothing written."""


def training_data(
    case: str, overrides: Sequence[str] = (), *, data: Sequence[str] = ()
) -> list[str]:
    """
    The overrides by which a training run reads *case*, or the datasets of *data*.

    Each dataset that does not exist is recorded without a simulation, under the
    ``paths.data_root`` of *overrides* or else under a root of the process for the
    values that *overrides* set, so that a test never reads the values of another.
    """
    data = data or (case,)
    # A value in a block that the run chooses or adds (``collision.mode`` with
    # ``collision=``) may not fit the case's own block, and goes on top of the record. So
    # does a value that points into the run's ``model``, which a simulation has not.
    chosen = tuple(
        f"{o.lstrip('+~').partition('=')[0].rpartition('@')[2]}."
        for o in overrides
        if not changes_values(o)
    )
    recorded = tuple(
        o
        for o in overrides
        if (changes_values(o) and not o.startswith(chosen) and "${model." not in o)
        or o.startswith("precision.")
    )
    root = _data_root(overrides)
    extra: list[str] = []
    if root is None:
        root = _record_root(recorded)
        extra = [f"paths.data_root={root}"]
    for name in data:
        _ensure_record(name, recorded, root)
    return [f"data=[{','.join(data)}]", *extra]


def _data_root(overrides: Sequence[str]) -> Path | None:
    """The ``paths.data_root`` that *overrides* set, if they set one."""
    for item in reversed(overrides):
        key, _, value = item.lstrip("+").partition("=")
        if key == "paths.data_root":
            return Path(value)
    return None


@cache
def _record_root(recorded: tuple[str, ...]) -> Path:
    """A data root for the records made with the overrides *recorded*, one per process,
    removed on exit."""
    root = Path(tempfile.mkdtemp(prefix="neurde-records-"))
    atexit.register(shutil.rmtree, root, ignore_errors=True)
    return root


def _ensure_record(name: str, recorded: Sequence[str], root: Path) -> None:
    """
    Record *name* with the overrides *recorded* under *root*, without a simulation.

    Composing a training run reads the record and the manifest, not the rollout. A
    dataset that a test wrote is left as it is.
    """
    head, _, last = name.rpartition("/")
    if len(last) == 8 and "/" in head:
        return
    if any(map(simulation_complete, (root / name).glob("*"))):
        return
    run_cfg = compose_case(name, [f"paths.data_root={root}", *recorded])
    directory = simulation_dir(run_cfg)
    directory.mkdir(parents=True, exist_ok=True)
    record = simulate_save_config(run_cfg)
    OmegaConf.save(OmegaConf.create(record), directory / CONFIG_FILENAME)
    rollout = full_tier_rollout_path(directory)
    rollout.parent.mkdir(parents=True, exist_ok=True)
    rollout.touch()
    publish_slot(directory, FULL_TIER)


@cache
def _default_model(case: str, task: str) -> str:
    """A model of the kind *task* trains that fits *case*'s physics."""
    if task == "train_collision":
        return "entropic_mlp"
    physics = compose_cfg(
        [f"sim={case}", "task=simulate", *_derived_grid_override(case)]
    ).physics.type
    return {
        "compressible_fluids": "learned_closure_mlp_g",
        "mhd": "learned_closure_mlp_mhd",
    }.get(physics, "learned_closure_mlp_f")


@cache
def _derived_grid_override(case: str) -> tuple[str, ...]:
    """
    The ``paths.preprocessing_dir`` of a case that derives its grid, empty for the rest.

    The derived grid is a preprocessing output, not a tracked file, so a case that asks
    for one is derived once per process into a temporary directory the process removes
    on exit.
    """
    marker = compose_cfg([f"sim={case}", "task=optimize_grid", *CPU_OVERRIDES])
    if MARKER_KEY not in marker:
        return ()
    from tests.support.optimal_grid import derive_optimal_grid_file

    root = Path(tempfile.mkdtemp(prefix="optimal_grid_"))
    atexit.register(shutil.rmtree, root, ignore_errors=True)
    derive_optimal_grid_file(case, root)
    return (f"paths.preprocessing_dir={root}",)


def _with_model(case: str, task: str, overrides: Sequence[str]) -> list[str]:
    """*overrides*, with a default ``model=`` for a task that trains one and names
    none."""
    names_one = any(item.startswith("model=") or "@model" in item for item in overrides)
    if task in TRAINING_TASKS and not names_one:
        return [f"model={_default_model(case, task)}", *overrides]
    return list(overrides)


def changes_values(override: str) -> bool:
    """Whether *override* sets a value of the simulation or loads a preset into it by
    package, as opposed to choosing a group, adding or deleting."""
    key = override.partition("=")[0]
    return (
        not override.startswith(("+", "~"))
        and ("." in key or "@" in key)
        and sets_simulation(override)
    )


def compose_case(
    case: str,
    overrides: Sequence[str] = (),
    *,
    task: str = "simulate",
    data: Sequence[str] = (),
) -> NeurdeRunConfig:
    """
    Compose *case* for *task* as a deterministic single-process CPU run.

    A training task that names no model gets the default one of its physics. With *data*,
    the run names those datasets (``data=[...]``) and no case file: *case* then only
    picks the default model and grid.
    """
    chosen = next(
        (o.partition("=")[2] for o in overrides if o.startswith("task=")), task
    )
    if chosen.startswith(("train", "eval", "coarse_grain")) and not any(
        "synthetic" in o for o in overrides
    ):
        return compose_run_config(
            [
                *training_data(case, overrides, data=data),
                f"task={task}",
                *CPU_OVERRIDES,
                *_with_model(case, task, overrides),
            ]
        )
    return compose_run_config(
        [
            f"data=[{','.join(data)}]" if data else f"sim={case}",
            f"task={task}",
            *CPU_OVERRIDES,
            *_derived_grid_override(case),
            *_with_model(case, task, overrides),
        ]
    )


def train_task(run_cfg: NeurdeRunConfig) -> TrainTaskConfig:
    """The task of a run composed for a training task, which carries the trainer's
    block."""
    assert isinstance(run_cfg.task, TrainTaskConfig)
    return run_cfg.task


def train_loss(run_cfg: NeurdeRunConfig) -> dict[str, LossTerm]:
    """The loss terms a run composed for a training task trains on."""
    return present(train_task(run_cfg).train.loss)


def learned_closure(run_cfg: NeurdeRunConfig, label: str) -> LearnedClosure:
    """The learned closure closure of population *label* in a composed run."""
    closure = (
        run_cfg.equilibrium_closures[label] if run_cfg.equilibrium_closures else None
    )
    assert isinstance(closure, LearnedClosure)
    return closure


def parameters_of[T: BaseParameters](run_cfg: NeurdeRunConfig, kind: type[T]) -> T:
    """The authored physics parameters of a run, as the *kind* its physics states."""
    parameters = run_cfg.simulation.physics.parameters
    assert isinstance(parameters, kind)
    return parameters


def solver_config_of[T: SolverConfigBase](run_cfg: NeurdeRunConfig, kind: type[T]) -> T:
    """The solver block of a run, as the *kind* its ``solver.type`` names."""
    solver = run_cfg.simulation.solver
    assert isinstance(solver, kind), (
        f"solver.type={solver.type!r} is not a {kind.__name__}"
    )
    return solver


def coarse_task(run_cfg: NeurdeRunConfig) -> CoarseGrainTaskConfig:
    """The task of a run composed for ``coarse_grain``."""
    assert isinstance(run_cfg.task, CoarseGrainTaskConfig)
    return run_cfg.task


def eval_task(run_cfg: NeurdeRunConfig) -> EvalTaskConfig:
    """The task of a run composed for an evaluation task, which carries its block."""
    assert isinstance(run_cfg.task, EvalTaskConfig)
    return run_cfg.task


def compose_case_cfg(
    case: str, overrides: Sequence[str] = (), *, task: str = "simulate"
) -> DictConfig:
    """
    The composed (finalized, not yet validated) Hydra config of `compose_case`.

    For a test that compares what compose leaves in the plain config (a group's block on
    the case, the marker keys) with the typed run built from it.
    """
    problem = (
        training_data(case, overrides)
        if task.startswith(("train", "eval", "coarse_grain"))
        else [f"sim={case}"]
    )
    return compose_cfg(
        [
            *problem,
            f"task={task}",
            *CPU_OVERRIDES,
            *_derived_grid_override(case),
            *_with_model(case, task, overrides),
        ]
    )


@cache
def compose_synthetic(
    case: str, sampling: str, *extra: str, population: str = "F"
) -> NeurdeRunConfig:
    """
    A synthetic learned closure pretraining run of *case*: the ``synthetic`` recipe (the
    ``learned_closure_synthetic`` dataloader) fed by the *sampling* profile
    (``configs/sampling/<sampling>.yaml``) for *population*, no rollout on disk behind
    it.

    *extra* are further Hydra overrides (a closure group, a ``++sampling.<key>``).
    """
    return compose_case(
        case,
        [
            f"task.population={population}",
            "recipe=synthetic",
            f"sampling={sampling}",
            "task.train.loop.max_steps=1000",
            *extra,
        ],
        task="train_closure",
    )


def compose_synthetic_learned_closure(*extra: str) -> NeurdeRunConfig:
    """
    The synthetic learned closure pretraining run of the Orszag-Tang case: sampled macroscopic
    MHD states (``mhd_macroscopic``), no rollout on disk behind it.
    """
    return compose_synthetic("mhd/orszag_tang_vortex", "mhd_macroscopic", *extra)


def minimal_physics_config() -> PhysicsConfig:
    """`testing/minimal`'s physics, as the composed case holds it."""
    return compose_case("testing/minimal").simulation.physics


def physics_config(type_name: str, **sections: Any) -> dict[str, Any]:
    """
    Physics config dict with the Pydantic ``type`` discriminator.

    ``reference`` is accepted at the top level and nested under ``parameters``,
    where the schema puts it, so a test states the reference beside the rest of the
    physics' sections.
    """
    reference = sections.pop("reference", None)
    if reference is not None:
        parameters = dict(sections.get("parameters") or {})
        parameters["reference"] = reference
        sections["parameters"] = parameters
    return {"type": type_name, **sections}


def physics_config_for(cls: type, **sections: Any) -> dict[str, Any]:
    """A typed physics config dict for a registered physics class."""
    import neurde.physics_schemes.plugins  # noqa: F401  (populates PHYSICS_REGISTRY)

    for name, registered_cls in PHYSICS_REGISTRY.items():
        if registered_cls is cls:
            return physics_config(name, **sections)
    if issubclass(cls, BasePhysics) and cls.registered_name is not None:
        return physics_config(cls.registered_name, **sections)
    raise TypeError(f"No registered physics type for {cls!r}")


CASE_SOD_SUBSONIC = "sod/subsonic"
CASE_SOD_TRANSONIC = "sod/transonic"
CASE_SWE_TEST_RUN = "shallow_water/test_run"
CASE_ACOUSTIC_MONOPOLE = "acoustic/monopole"
CASE_ACOUSTIC_DIPOLE = "acoustic/dipole"
CASE_TGV_RE50K = "taylor_green_vortex/Re-50k_Ma-1en1"
CASE_MHD_ORSZAG = "mhd/orszag_tang_vortex"
CASE_MHD_COALESCENCE = "mhd/coalescence_instability"
CASE_DOUBLY_PERIODIC_RE50K = "doubly_periodic/shear_layer"
CASE_KOLMOGOROV_RE50K = "kolmogorov/Re-50k_Ma-1en1"
CASE_HIT_RE50K = "homogeneous_isotropic_turbulence/Re-50k_Ma-1en1"


SI_LENGTH = 2.0
SI_TIME = 0.5
SI_DENSITY = 4.0
SOD_EOS_TEMPERATURE_SCALE = 16.0


def apply_si_gauge(
    run_cfg: NeurdeRunConfig,
    *,
    density: float = 1.0,
    temperature: float = 1.0,
    length: float = SI_LENGTH,
    time: float = SI_TIME,
) -> None:
    """SI discretization + unit system for gauge/resolution sweeps."""
    run_cfg.simulation.discretization.spatial.set_resolution(length)
    run_cfg.simulation.discretization.temporal.set_resolution(time)
    apply_unit_system(run_cfg, system="SI", density=density, temperature=temperature)


def convert_sod_to_physical(
    run_cfg: NeurdeRunConfig,
    *,
    density: float = SI_DENSITY,
    dim: int = 2,
) -> None:
    """
    Rewrite sod Riemann ICs and viscosity into SI at the test anchor.

    ``density`` is the IC conversion anchor (fixed ``SI_DENSITY`` for gauge sweeps),
    not the free density gauge in ``units.characteristic_scales``.
    """
    sf = all_scale_factors(
        {
            "mass": density * SI_LENGTH**dim,
            "length": SI_LENGTH,
            "time": SI_TIME,
            "temperature": SOD_EOS_TEMPERATURE_SCALE,
        },
        dim,
    )
    sp = parameters_of(run_cfg, CompressibleFluidsParameters)
    run_cfg.simulation.initial_conditions = riemann_in_units(
        run_cfg.simulation.initial_conditions, sf
    )
    sp.dynamic_viscosity = present(sp.dynamic_viscosity) * sf["dynamic_viscosity"]
    sp.R_specific = 1.0 * sf["R_specific"]


def apply_si_sod_gauge(
    run_cfg: NeurdeRunConfig,
    *,
    density: float = SI_DENSITY,
) -> None:
    """SI discretization + sod physical IC rewrite for end-to-end rollouts."""
    apply_si_gauge(run_cfg, density=density)
    convert_sod_to_physical(run_cfg)


def apply_lattice_gauge(
    run_cfg: NeurdeRunConfig,
    *,
    density: float | None = None,
    temperature: float | None = None,
    **extra_scales: float,
) -> None:
    """Set ``run_cfg.simulation.units`` to a validated lattice gauge (simulate path)."""
    scales: dict[str, float] = dict(extra_scales)
    if density is not None:
        scales["density"] = density
    if temperature is not None:
        scales["temperature"] = temperature
    run_cfg.simulation.units = UnitsConfig.model_validate(
        {"system": "lattice", "characteristic_scales": scales}
    )


def apply_unit_system(
    run_cfg: NeurdeRunConfig,
    *,
    system: str,
    density: float = 1.0,
    temperature: float = 1.0,
) -> None:
    """
    Set ``run_cfg.simulation.units`` to a validated physical unit system (simulate path).

    ``density``/``temperature`` are the free-gauge characteristic scales expressed
    in ``system`` units; length/time scales stay pinned to the discretization
    resolution. Temperature is not a free gauge for EOS physics (they derive
    their own scale) — leave it at the default 1.0 unless the physics has no EOS.
    """
    run_cfg.simulation.units = UnitsConfig.model_validate(
        {
            "system": system,
            "characteristic_scales": {"density": density, "temperature": temperature},
        }
    )


def set_spatial_grid(
    discretization: DiscretizationConfig,
    grid: list[int] | tuple[int, ...],
) -> None:
    """
    Override ``spatial.grid`` on an already-validated discretization.

    The cell size stays and the domain follows it, so grid, length and resolution still
    describe one grid.
    """
    spatial = discretization.spatial
    spatial.grid = list(grid)
    spatial.set_resolution(float(present(spatial.resolution)))


def apply_periodic_box(
    run_cfg: NeurdeRunConfig, grid: Sequence[int], *, steps: int
) -> None:
    """
    Close *run_cfg* on a small box: *grid* cells, *steps* steps, periodic on every axis, no
    lattice shift.

    The shape of a rollout that has nowhere for a conserved quantity to go, and that
    streams on an integer lattice (a permutation): the cases that shrink a composed run
    to ask what a closed domain preserves, or how a wave decays in one.
    """
    set_spatial_grid(run_cfg.simulation.discretization, list(grid))
    run_cfg.simulation.discretization.temporal.set_steps(steps)
    run_cfg.simulation.lattice.shifts = [0.0] * len(grid)
    run_cfg.simulation.boundary_conditions = periodic_everywhere(len(grid))


def multipole_sources(run_cfg: NeurdeRunConfig) -> list[MultipoleSourceConfig]:
    """The sources of *run_cfg*'s ``multipole_sources`` forcing term, editable in place."""
    forcing = run_cfg.simulation.physics.forcing_term
    if not isinstance(forcing, MultipoleSourcesForcingTermConfig):
        raise TypeError(
            f"{run_cfg.simulation.id} has no multipole_sources forcing term"
        )
    return forcing.sources


def set_multipole_sources(
    run_cfg: NeurdeRunConfig, sources: list[MultipoleSourceConfig] | None
) -> None:
    """
    Give *run_cfg*'s physics these sources as its forcing term, or none.

    The run's runtime control follows, as it does when a case is composed: the drivers
    of the sources it replaces go (their bindings and the tracks generated for them) and
    the new sources' ``drive:`` blocks are folded in.
    """
    prefix = ".".join(SOURCES_PREFIX) + "."
    control = run_cfg.runtime_control
    if control is not None:
        replaced = (
            []
            if run_cfg.simulation.physics.forcing_term is None
            else multipole_sources(run_cfg)
        )
        generated = {
            f"{source.control_id}.{name}"
            for source in replaced
            for name in source.drive or {}
        }
        control = control.model_copy(
            update={
                "bindings": [
                    b for b in control.bindings if not b.target.startswith(prefix)
                ],
                "tracks": {
                    name: track
                    for name, track in control.tracks.items()
                    if name not in generated
                },
            }
        )
    run_cfg.simulation.physics = run_cfg.simulation.physics.model_copy(
        update={
            "forcing_term": None
            if sources is None
            else MultipoleSourcesForcingTermConfig(
                type="multipole_sources", sources=sources
            )
        }
    )
    run_cfg.runtime_control = collect_source_drivers(
        None if sources is None else [s.model_dump(exclude_none=True) for s in sources],
        control,
    )


def with_case_update(run_cfg: NeurdeRunConfig, **changes: object) -> NeurdeRunConfig:
    """
    *run_cfg* with fields of its case replaced, without validation: a composed run edited.

    The way a refusal test makes a run the compose step would never emit (a case with
    the wrong physics, no viscosity, a non-zero lattice shift): compose a real case, then
    replace what the validator under test must reject. *changes* are ``case`` fields
    by name (``physics=``, ``lattice=``, ``discretization=``).
    """
    return run_cfg.model_copy(
        update={"simulation": run_cfg.simulation.model_copy(update=changes)}
    )


def compose_resumed(
    case: str, overrides: Sequence[str] = (), *, task: str = "train_closure"
) -> NeurdeRunConfig:
    """
    *case* composed for *task* and launched as a resume: the run the launcher builds.

    The only public path that applies the resume policy (it recomposes the stored run,
    compares it to this one and keeps the resumed run's own directory) is the launcher's
    `build_run_config`, so it is called here, from the composed config, and nowhere in
    a test body. *overrides* carry ``paths.resume_from`` or ``task.train.from_checkpoint``.
    """
    # Imported here: the launcher sets process-level environment on import.
    from neurde.apps._launch import build_run_config

    cfg = compose_cfg(
        [
            *training_data(case, overrides),
            f"task={task}",
            *_with_model(case, task, overrides),
        ]
    )
    return build_run_config(cfg, apply_resume=True)


def riemann_in_units(
    initial: CaseInitialConditions | None, factors: Mapping[str, float]
) -> CaseInitialConditions:
    """
    A lattice-valued Riemann problem (``left``, ``right``) in another unit system:

    each state field by its own factor. The interface is a fraction of the domain, so it
    has no unit to convert.
    """
    assert initial is not None and initial.model_extra is not None
    problem = initial.model_extra

    def side(state: Mapping[str, float]) -> dict[str, float]:
        assert state.keys() <= {"density", "temperature"}
        return {name: value * factors[name] for name, value in state.items()}

    return initial.model_copy(
        update={
            "left": side(problem["left"]),
            "right": side(problem["right"]),
        }
    )


def load_case_initialize(run_cfg: NeurdeRunConfig) -> InitializeFn:
    return load_initialize(
        load_group_module(case_group(str(run_cfg.simulation_name)), "initialize")
    )


def periodic_everywhere(dimension: int) -> BoundaryConditions:
    """Boundary conditions that wrap every axis of a *dimension*-dimensional domain."""
    return BoundaryConditions.model_validate(
        {"Periodic": {"axes": ["x", "y", "z"][:dimension]}}
    )


def periodic_axis_names(run_cfg: NeurdeRunConfig) -> list[str]:
    """The names of the axes the case wraps around."""
    periodic = run_cfg.simulation.boundary_conditions.Periodic
    return [] if periodic is None else list(periodic.axes)


def with_face_boundary(
    case: str,
    axis: str,
    side: str,
    type: str,
    *,
    keep_periodic: bool = True,
    **params: float | str | bool,
) -> list[str]:
    """
    Overrides that give *case* one domain face of *type* where it authors none.

    The case's other periodic axes stay periodic unless *keep_periodic* is false (every
    face but this one open); *axis* stops being periodic and its *side* face (``"low"`` or ``"high"``) takes the condition *type* with *params* (a
    face no shipped case authors: convective outflow, pressure outlet, Robin). The
    other face of *axis* is left open. Hand the list to `compose_case` or
    `fresh_solver_for` after the grid override.
    """
    run_cfg = compose_case(case)
    periodic = periodic_axis_names(run_cfg)
    kept = [name for name in periodic if name != axis and keep_periodic]
    face = ", ".join(
        [
            f"type: {type}",
            *(f"{key}: {_hydra_scalar(value)}" for key, value in params.items()),
        ]
    )
    config = f"{axis}: {{{side}: {{{face}}}}}"
    if kept:
        config = f"Periodic: {{axes: [{', '.join(kept)}]}}, {config}"
    return ["~boundary_conditions", f"+boundary_conditions={{{config}}}"]


def _hydra_scalar(value: float | str | bool) -> str:
    """*value* as Hydra's override grammar writes a scalar."""
    if isinstance(value, bool):
        return "true" if value else "false"
    return str(value)


def build_run_config_from_argv(
    argv: Sequence[str], *, apply_resume: bool = True
) -> NeurdeRunConfig:
    """
    The run config the real train app builds from *argv* (program name first).

    The production path: the program name and the ``hydra.*`` arguments (which Hydra's
    own launcher consumes) are dropped, the rest is composed with the public
    `compose_cfg` (override normalisation and the simulations search path included), and
    the result goes through `neurde.apps._launch.build_run_config`, which with
    *apply_resume* applies ``paths.resume_from`` and refuses a checkpoint whose
    architecture disagrees with the overrides.
    """
    from neurde.apps._launch import build_run_config

    overrides = [item for item in argv[1:] if not item.startswith("hydra.")]
    return build_run_config(compose_cfg(overrides), apply_resume=apply_resume)

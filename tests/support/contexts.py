# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""Real contexts for models and physics a test builds by hand, with no run behind them,
and the context of a composed run built the way `get_model` builds one."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from typing import Any, overload

import torch
from neurde.config.common.discretization import (
    DiscretizationConfig,
    resolve_discretization,
)
from neurde.config.common.lattice import LatticeConfig
from neurde.config.components.domain_decomposition import DomainDecompositionConfig
from neurde.config.physics.base import BaseParameters
from neurde.config.plain import to_plain_value
from neurde.config.run_models import NeurdeRunConfig
from neurde.config.tagged_unions import validate_physics_config
from neurde.context.build import build_context, lattice_context
from neurde.context.context import NeurdeContext
from neurde.context.identity import Identity
from neurde.context.numeric import Numeric
from neurde.context.reload import Reload
from neurde.fields.variables.registry import Variables
from neurde.grid import SpatialGrid, TimeAxis
from neurde.grid.link_frame import LinkFrame
from neurde.grid.medium_links import MediumLinks
from neurde.initialization.context import InitializeContext
from neurde.logging import NeurdeProcessLog
from neurde.obstacles.geometry import BaseObstacle
from neurde.obstacles.loader import load_case_obstacles
from neurde.physics_schemes.acoustic.medium import MediumGrid
from neurde.physics_schemes.acoustic.parameters import AcousticPhysicsParameters
from neurde.physics_schemes.acoustic.physics import Acoustic
from neurde.physics_schemes.base.parameters import complete_parameters, parameters_hook
from neurde.physics_schemes.base.physics import BasePhysics
from neurde.physics_schemes.base.physics_parameters import BasePhysicsParameters
from neurde.physics_schemes.registry import get_physics_class
from neurde.runtime.distributed.domain import build_domain_decomposition
from neurde.runtime.distributed.layout import AxisNeighbors, DomainDecomposition
from neurde.runtime.distributed.process import make_process_config
from neurde.units.table import Units
from tests.support.assertions import narrow
from tests.support.cases import compose_case

CPU64 = Numeric(dtype=torch.float64, device=torch.device("cpu"))

WEAKLY_COMPRESSIBLE = validate_physics_config(
    {
        "type": "weakly_compressible_isothermal_fluids",
        "parameters": {"reynolds": 100.0, "mach": 0.1},
    }
)


def grid_config(
    grid: Sequence[int], *, dx: float = 1.0, dt: float = 1.0
) -> DiscretizationConfig:
    """A provided grid of *grid* cells, *dx* wide, stepped by *dt*: a build input."""
    return DiscretizationConfig.model_validate(
        {
            "spatial": {"type": "provided", "grid": list(grid), "resolution": dx},
            "temporal": {"type": "provided", "grid": 1, "resolution": dt},
        }
    )


def adaptive_time(*, t_end: float, max_steps: int | None = None) -> TimeAxis:
    """A time axis (on a 16-cell line) that is adaptive: it runs to *t_end*, in at most
    *max_steps* accepted steps when that is stated."""
    temporal: dict[str, object] = {"type": "adaptive", "length": t_end, "unit": "-"}
    if max_steps is not None:
        temporal["grid"] = max_steps
    return TimeAxis.from_config(
        DiscretizationConfig.model_validate(
            {
                "spatial": {
                    "type": "provided",
                    "grid": [16],
                    "length": [1.0],
                    "resolution": 1.0 / 16,
                    "unit": "-",
                },
                "temporal": temporal,
            }
        )
    )


def fixed_time(steps: int) -> TimeAxis:
    """A time axis (on a 16-cell line) stepped *steps* times at a fixed step."""
    return TimeAxis.from_config(
        DiscretizationConfig.model_validate(
            {
                "spatial": {
                    "type": "provided",
                    "grid": [16],
                    "length": [1.0],
                    "resolution": 1.0 / 16,
                    "unit": "-",
                },
                "temporal": {
                    "type": "provided",
                    "grid": steps,
                    "resolution": 1.0e-3,
                    "unit": "-",
                },
            }
        )
    )


def run_grid(
    run_cfg: NeurdeRunConfig, discretization: DiscretizationConfig | None = None
) -> SpatialGrid:
    """*discretization* (default: *run_cfg*'s own), resolved."""
    return SpatialGrid.from_config(
        resolve_discretization(discretization or run_cfg.simulation.discretization)
    )


def with_link_frame(context: NeurdeContext, frame: LinkFrame) -> None:
    """Give *context*'s grid the link frame *frame*, as `build_context` does once the
    physics' units are declared."""
    context.grid = replace(context.grid, link_frame=frame)


def run_numeric(run_cfg: NeurdeRunConfig) -> Numeric:
    """*run_cfg*'s precision on the CPU, as `build_context` sets it."""
    return Numeric(dtype=run_cfg.precision.torch_dtype, device=torch.device("cpu"))


def grid_context(
    grid: Sequence[int],
    *,
    domain: DomainDecomposition | None = None,
    dx: float = 1.0,
    dt: float = 1.0,
) -> NeurdeContext:
    """
    A real context on *grid*, in lattice units, for models built by hand.

    Built the way a model with no case behind it is (`lattice_context`): a weakly
    compressible physics at Re = 100, Ma = 0.1 supplies the parameters, every scale is
    1, and *domain* is this rank's view (the one-rank layout by default). A model
    bound to this converts nothing: hand it carriers tagged ``"lattice"``.
    """
    return lattice_context(
        WEAKLY_COMPRESSIBLE,
        lattice_config=LatticeConfig(type="D2Q9"),
        discretization=grid_config(grid, dx=dx, dt=dt),
        domain_decomposition=domain,
        numeric=CPU64,
        logger=NeurdeProcessLog.null("tests.support"),
    )


def physics_test_context(
    physics_cls: type[BasePhysics[Any]],
    physics_parameters: BasePhysicsParameters,
    *,
    table: Units,
    grid: Sequence[int] = (8, 8),
    dx: float = 1.0,
    dt: float = 1.0,
    numeric: Numeric = CPU64,
) -> NeurdeContext:
    """
    The context a physics of *physics_cls* runs in: *table*, a one-rank grid and
    *physics_parameters* in the case's units.

    Everything is real, as `build_context` would make it, except that the caller
    states the parameters and the table instead of a composed run.
    """
    config = grid_config(grid, dx=dx, dt=dt)
    cells, time = SpatialGrid.from_config(config), TimeAxis.from_config(config)
    return NeurdeContext(
        units=table,
        variables=Variables(),
        grid=cells,
        time=time,
        layout=DomainDecomposition.disabled(global_grid=cells.counts),
        physics_cls=physics_cls,
        physics_parameters=physics_parameters,
        numeric=numeric,
    )


def acoustic_parameters(context: NeurdeContext) -> AcousticPhysicsParameters:
    """The acoustic physics parameters of *context*, typed."""
    parameters = context.physics_parameters
    assert isinstance(parameters, AcousticPhysicsParameters)
    return parameters


def case_context(
    run_cfg: NeurdeRunConfig,
    *,
    logger: NeurdeProcessLog | None = None,
    discretization: DiscretizationConfig | None = None,
    reload: Reload | None = None,
) -> NeurdeContext:
    """*run_cfg*'s context on CPU, on its own grid unless *discretization* is given."""
    context, _ = build_context(
        run_cfg,
        discretization=resolve_discretization(
            discretization or run_cfg.simulation.discretization
        ),
        device=torch.device("cpu"),
        reload=reload,
        logger=logger or NeurdeProcessLog.null("tests.support"),
    )
    return context


def identity_of(context: NeurdeContext) -> Identity:
    """The identity of a context built for a run, which a mesh-built one has none of."""
    assert context.identity is not None
    return context.identity


def initialize_context(case: str, *overrides: str) -> InitializeContext:
    """
    The context an initialize hook of *case* is handed: the composed run's own.

    ``InitializeContext.from_run`` over the composed case; a test that varies one field
    (the case id, the boundary, the dimension) uses `dataclasses.replace` on the result.
    """
    return InitializeContext.from_run(compose_case(case, overrides))


@overload
def complete_physics_parameters(
    run_cfg: NeurdeRunConfig,
    authored: BaseParameters | None = None,
    *,
    obstacles: Sequence[BaseObstacle] | None = None,
    logger: NeurdeProcessLog | None = None,
) -> BaseParameters: ...


@overload
def complete_physics_parameters[T: BaseParameters](
    run_cfg: NeurdeRunConfig,
    authored: BaseParameters | None = None,
    *,
    obstacles: Sequence[BaseObstacle] | None = None,
    logger: NeurdeProcessLog | None = None,
    kind: type[T],
) -> T: ...


def complete_physics_parameters(
    run_cfg: NeurdeRunConfig,
    authored: BaseParameters | None = None,
    *,
    obstacles: Sequence[BaseObstacle] | None = None,
    logger: NeurdeProcessLog | None = None,
    kind: type[BaseParameters] = BaseParameters,
) -> BaseParameters:
    """
    *authored* (default: the case's own physics parameters) completed as the context
    builder completes them, on *run_cfg*'s grid, obstacles and initial conditions.

    The completion step on its own, for a test that asks what it fills in or whether
    it is a fixed point; a run's context holds the lifted result, not this one.
    *obstacles* stand in for the obstacles the case authors (build them with
    `tests.support.obstacles`), and *logger* receives what the completion says (a silent
    one by default).
    """
    physics_cls = get_physics_class(str(run_cfg.simulation.physics.type))
    grid = SpatialGrid.from_config(
        resolve_discretization(run_cfg.simulation.discretization)
    )
    case_obstacles = load_case_obstacles(run_cfg, grid, run_numeric(run_cfg))
    stated = run_cfg.simulation.physics.parameters if authored is None else authored
    if stated is None:
        raise ValueError(
            f"{run_cfg.simulation.id} states no physics parameters to complete"
        )
    completed = complete_parameters(
        physics_cls,
        stated,
        grid=replace(grid, physical_dimension=stated.dimension or grid.D),
        obstacles=case_obstacles
        if obstacles is None
        else replace(case_obstacles, link_walls=tuple(obstacles)),
        initial_conditions=to_plain_value(run_cfg.simulation.initial_conditions) or {},
        case_hook=parameters_hook(run_cfg),
        case_id=str(run_cfg.simulation.id),
        members=int(run_cfg.simulation.N_simulations),
        numeric=run_numeric(run_cfg),
        logger=logger or NeurdeProcessLog.null("tests.support"),
    )
    return narrow(completed, kind)


def tensor_leaves(parameters: BasePhysicsParameters) -> dict[str, torch.Tensor]:
    """
    The tensor-valued parameters of *parameters* by name: stated fields and derived
    ones.

    For a test that asks whether every number came back, rather than one it names; read
    through the parameters' own lookup, so a renamed field is a missing key and not a
    silent pass.
    """
    leaves: dict[str, torch.Tensor] = {}
    for name in parameters.own_names():
        value = parameters.by_name(name)
        if isinstance(value, torch.Tensor):
            leaves[name] = value
    return leaves


def sharded_domain(
    global_grid: Sequence[int],
    *,
    mesh_shape: Sequence[int],
    halo_width: Sequence[int] | int = 0,
    periodic: bool = True,
    rank: int = 0,
) -> DomainDecomposition:
    """
    *rank*'s slice of *global_grid* cut along *mesh_shape*, as
    `build_domain_decomposition` makes it for a job of ``prod(mesh_shape)`` processes.

    Enabled, with the real owned window, halo widths and neighbours; no device mesh. The
    reductions over it need a process group (`tests.support.externals`).
    """
    world_size = 1
    for size in mesh_shape:
        world_size *= int(size)
    return build_domain_decomposition(
        list(global_grid),
        make_process_config(
            device=torch.device("cpu"),
            rank=rank,
            world_size=world_size,
            is_distributed=True,
        ),
        DomainDecompositionConfig(
            enabled=True,
            mesh_shape=[int(size) for size in mesh_shape],
            halo_width=halo_width if isinstance(halo_width, int) else list(halo_width),
        ),
        periodic=periodic,
    )


def y_shard_domain(*, halo_y: int) -> DomainDecomposition:
    """
    One rank's core of a 48 x 120 grid split in y: local 48 x 60 at the origin, with
    *halo_y* cells of halo on axis 1 and no neighbours.

    The layout the immersed-boundary ownership and halo checks are stated on; built
    directly because the window is the lower half whatever the rank count.
    """
    return DomainDecomposition(
        enabled=True,
        rank=0,
        world_size=1,
        periodic=False,
        mesh_shape=(1, 1),
        mesh_coords=(0, 0),
        sharded_axes=(1,),
        halo_widths=(0, halo_y),
        global_grid=(48, 120),
        local_grid=(48, 60),
        global_start=(0, 0),
        global_end=(48, 60),
        spatial_slice=(slice(0, 48), slice(0, 60)),
        axis_neighbors=(AxisNeighbors(None, None), AxisNeighbors(None, None)),
    )


def halo_domain(
    global_grid: Sequence[int], *, halo_width: Sequence[int], periodic: bool
) -> DomainDecomposition:
    """
    One rank that owns all of *global_grid* and carries *halo_width* cells of halo.

    Enabled, with every axis of positive halo marked sharded: `exchange_halo` pads the
    field and fills the halo itself (a periodic wrap, or the edge copied where the box
    is open) with no peer to talk to. `sharded_domain` cannot make this layout, because
    a mesh of one rank is the disabled stub, so it is built directly from the grid.
    """
    n = len(global_grid)
    grid = tuple(int(g) for g in global_grid)
    halos = tuple(int(h) for h in halo_width)
    sharded = tuple(axis for axis, halo in enumerate(halos) if halo > 0)
    wrap = AxisNeighbors(0, 0) if periodic else AxisNeighbors(None, None)
    return DomainDecomposition(
        enabled=True,
        rank=0,
        world_size=1,
        periodic=periodic,
        mesh_shape=(1,) * n,
        mesh_coords=(0,) * n,
        sharded_axes=sharded,
        halo_widths=halos,
        global_grid=grid,
        local_grid=grid,
        global_start=(0,) * n,
        global_end=grid,
        spatial_slice=tuple(slice(0, g) for g in grid),
        axis_neighbors=tuple(
            wrap if axis in sharded else AxisNeighbors(None, None) for axis in range(n)
        ),
    )


def with_layers(
    physics: Acoustic,
    *,
    density: torch.Tensor,
    link_scale: torch.Tensor,
    kinematic_viscosity: torch.Tensor,
    region: torch.Tensor,
) -> None:
    """Hand a built *physics* a layered medium laid out as given, and its context the
    frame of that medium's link scale: the two a layered run's build makes from its
    layers."""
    with_link_frame(physics.context, LinkFrame(link_scale))
    physics.medium = MediumGrid(
        density=density,
        links=MediumLinks(scale=link_scale, region=region, midpoint_degree=1),
        kinematic_viscosity=kinematic_viscosity,
        axis=0,
    )


def patch_parameter(
    context: NeurdeContext, path: tuple[str, ...], value: float | str | torch.Tensor
) -> None:
    """
    One leaf of a context's physics parameters set to *value*, given in the case's
    units.

    A test's way to put a parameter somewhere a case cannot state it (a negative
    viscosity, a changed gas constant). The leaf is written to the parameters in the
    case's units. In the solver's units the context takes their conversion, so every
    other leaf stays exactly as it was converted. *path* is ``(name,)`` for a stated
    parameter or ``("reference", name)``.
    """
    leaf = context.numeric.tensor(value) if isinstance(value, (int, float)) else value
    name = path[-1]
    parameters = context.physics_parameters.case
    if path[:1] == ("reference",):
        patched = replace(
            parameters, reference=replace(parameters.reference, **{name: leaf})
        )
    else:
        patched = replace(parameters, **{name: leaf})
    context.physics_parameters = (
        patched.converted(context.units) if context.in_solver_units else patched
    )

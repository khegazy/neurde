# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The case of a run: its physics, grid and the config-group selections around them.

The file holds :class:`SimulationConfig`, the schema of the ``case:`` block. Each group field
takes the preset that a Hydra ``defaults:`` entry selects.

The run config in ``run_models`` wraps the case with the task and the launch. The case
is a separate file so that ``neurde.context.dimension`` and
``neurde.solver.finite_volume.run_validation`` read a case without the run-level blocks.
"""

from __future__ import annotations

from typing import Annotated, Any, Literal

from pydantic import (
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    SerializeAsAny,
    model_validator,
)

from neurde.config.collisions.common.base_collision import (
    COLLISION_CONFIGS,
    CollisionConfigBase,
    NumericCollision,
)
from neurde.config.common.boundary_conditions import BoundaryConditions
from neurde.config.common.discretization import DiscretizationConfig
from neurde.config.common.lattice import LatticeConfig
from neurde.config.common.units import UnitsConfig
from neurde.config.components.assets import AssetSpec
from neurde.config.components.closure_base import ClosureConfig
from neurde.config.components.conservation_monitor import ConservationMonitorConfig
from neurde.config.components.initial_conditions import CaseInitialConditions
from neurde.config.components.physics import PhysicsConfig
from neurde.config.components.porous_medium import PorousMediumConfig
from neurde.config.components.refinement import PatchConfig
from neurde.config.components.solver import LBMSolverConfig, SolverConfig
from neurde.config.components.subgrid import SubgridConfig


class SimulationConfig(BaseModel):
    """
    The case of a run: identity, grid, physics and config-group selections.

    Hydra's ``defaults:`` list fills each group field from the matching
    ``configs/<group>/`` preset. A case owns its identity (``id``, ``group``), its grid,
    its boundary conditions, its sources and its deltas on the selected presets.
    """

    model_config = ConfigDict(extra="forbid", arbitrary_types_allowed=True)

    # The name of the case. With `group` it forms the case path `<group>/<id>`, which
    # names the output directory.
    id: str
    # The group of the case, the directory under `simulations/` that holds it. `None`
    # leaves the case path as `id` alone.
    group: str | None = None
    # The unit system, either a name (`lattice`, `SI`, `CGS`, `custom` or `none`) or a
    # `units:` block with scales and tolerances.
    units: str | UnitsConfig
    # The number of simulations, realizations of the case, that one run computes
    # together as a batch.
    N_simulations: int = 1
    # The grid and the time stepping: a spatial block, or an `optimal` block that the
    # preprocessing app resolves, and a temporal block.
    discretization: DiscretizationConfig
    # Filled at compose from the solver labels unless the YAML sets it.
    simulation_subdir: str | None = None

    # Composable physics groups, selected in the ``defaults:`` list (``/physics: ...``).
    physics: PhysicsConfig
    # The collision operator of the lattice step, `{type, method, ...}`. A case describes
    # a simulation, so it takes a numeric collision only (a `NumericCollision`); a learned
    # one is a model's. The LBM solver refuses `None`. A finite-volume run relaxes by BGK
    # and takes `None` or BGK.
    collision: (
        Annotated[
            SerializeAsAny[CollisionConfigBase],
            BeforeValidator(
                COLLISION_CONFIGS.subset("numeric collision", NumericCollision).validate
            ),
        ]
        | None
    ) = None
    # The closures of what the grid does not resolve: a subgrid-scale eddy viscosity and
    # the effective viscosity of a homogenized medium. Absent means none.
    subgrid: SubgridConfig = Field(default_factory=SubgridConfig)
    # The velocity set that the populations stream on.
    lattice: LatticeConfig
    # The solver: the case's own ``/solver:`` selection, else the lattice Boltzmann one.
    solver: SolverConfig = Field(default_factory=LBMSolverConfig)
    # The closures that generate the data, by population label (``F``, ``G``,
    # ``Gmag``). A closure with no setting is its ``type`` alone (``F: entropic``). They
    # are also the fallback of a deployed model. A learned model (``model=``) is laid
    # over them.
    equilibrium_closure: dict[str, ClosureConfig] | None = None

    # What the flow has: ``shocks``, ``turbulence``, ``wake`` (the vortices behind an
    # obstacle) or ``magnetic_divergence``. The loss terms of a training recipe and the
    # diagnostics of an eval recipe depend on it
    # (``neurde/runtime/hydra/recipe_terms.py``).
    features: (
        list[Literal["shocks", "turbulence", "wake", "magnetic_divergence"]] | None
    ) = None

    # The case data that sits next to the physics.
    boundary_conditions: BoundaryConditions
    # The obstacles of the case, each a mapping that the obstacle loader validates, in
    # the case's length units. `None` means none.
    obstacles: list[dict[str, Any]] | None = None
    # Initial conditions of a group only (profile paint, bumps). Physics step code must
    # not read it.
    initial_conditions: CaseInitialConditions | None = None
    # The external files the case reads, by name. The first use fetches each into the
    # cache.
    assets: dict[str, AssetSpec] = Field(default_factory=dict)
    # The fluid fraction of a medium whose grains the grid does not resolve.
    porous_medium: PorousMediumConfig | None = None
    # A refined patch of the coarse level (LBM slab, finite-volume box). Absent means one grid.
    refinement: PatchConfig | None = None

    # The training and eval resolution tier. For example 64 gives 64x64 data. ``full``
    # is the simulate grid.
    data_tier: int | str | None = None
    # The coarse-graining defaults that the case layers on.
    coarse_grain: dict[str, Any] | None = None
    # The monitor of the conserved quantities of a rollout. `None` runs without one.
    conservation_monitor: ConservationMonitorConfig | None = None

    @model_validator(mode="after")
    def _a_refinement_carries_only_what_a_patch_can(self) -> SimulationConfig:
        """
        Refuse a refined patch beside what a patch cannot carry.

        A patch is one block of cells. It has no treatment of a wall or an immersed
        obstacle, no porosity, and its sources are not exchanged with the coarse level.
        The coarse grid must be stated, and the patch must have its dimension. The
        hierarchies refuse the rest when they build.

        Returns:
            The case itself.

        Raises:
            ValueError: If the case has a refinement and obstacles, a porous medium or
                a forcing term, or does not state the coarse grid, or the patch and the
                grid differ in dimension.
        """
        refinement = self.refinement
        if refinement is None:
            return self
        if self.obstacles:
            raise ValueError(
                "refinement is not supported with obstacles: the patch has no "
                "treatment of a wall or an immersed obstacle"
            )
        if self.porous_medium is not None:
            raise ValueError(
                "refinement is not supported with a porous medium: the patch has "
                "no porosity"
            )
        if self.physics.forcing_term is not None:
            raise ValueError(
                "refinement is not supported with a forcing term: the patch's "
                "sources are not exchanged with the coarse level"
            )
        grid = self.discretization.spatial.grid
        if grid is None:
            raise ValueError(
                "refinement needs the coarse grid stated: discretization.spatial.grid"
            )
        if len(refinement.lo) != len(grid):
            raise ValueError(
                f"refinement has {len(refinement.lo)} dimensions, the grid {len(grid)}"
            )
        return self

    @model_validator(mode="after")
    def _a_finite_volume_run_ends_at_a_time_and_caps_its_steps(
        self,
    ) -> SimulationConfig:
        """
        Require the time axis that the finite-volume step runs on.

        The physics sets each step of a finite-volume run from the CFL number, so the axis is
        adaptive. Its ``length`` is the end time, and its ``grid`` caps the steps.

        Returns:
            The case itself.

        Raises:
            ValueError: If the solver is the finite-volume solver and the axis is not adaptive or lacks
                ``length`` or ``grid``.
        """
        if self.solver.type != "finite_volume":
            return self
        temporal = self.discretization.temporal
        if temporal.type != "adaptive":
            raise ValueError(
                "finite-volume discretization.temporal.type must be 'adaptive'; "
                f"got {temporal.type!r}."
            )
        if temporal.length is None or temporal.grid is None:
            raise ValueError(
                "finite-volume discretization.temporal requires length (t_end) and "
                "grid (max_steps cap)."
            )
        return self

    @model_validator(mode="after")
    def _spatial_length_is_knowable(self) -> SimulationConfig:
        """
        Require a domain length that is known before any grid exists.

        The physics parameters can take their reference length from it. A spatial block
        is ``type: data``, or states ``length``, or states ``grid`` and ``resolution``.
        An ``optimal`` case gets its grid from the preprocessing app, which checks it
        there.

        Returns:
            The case itself.

        Raises:
            ValueError: If the spatial block gives none of the three.
        """
        spatial = self.discretization.spatial
        if self.discretization.optimal is not None and spatial.grid is None:
            return self
        if spatial.type == "data" or spatial.length is not None:
            return self
        raise ValueError(
            "discretization.spatial must be type: data, or provide length, or provide "
            f"grid and resolution; case {self.id!r} gives grid={spatial.grid}, "
            f"resolution={spatial.resolution}"
        )


SIMULATION_KEYS = frozenset(SimulationConfig.model_fields) | {"sampling", "forecast"}
"""The root keys of a composed config that describe the simulation."""

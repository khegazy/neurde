# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Validation of the boundary conditions of a composed case, without a change to the case.

The file checks the face-first ``boundary_conditions`` of the case against
:class:`~neurde.config.common.boundary_conditions.BoundaryConditions`. For a finite-volume case it
also checks that :func:`resolve_finite_volume_axis_map` resolves the axis map. It discards the
map.

This file is separate from ``compose.py``, its only importer. The check needs the root
config for ``case.solver.type``, so it runs as a compose finalization step and not in
the case model.
"""

from __future__ import annotations

from omegaconf import DictConfig, OmegaConf

from neurde.config.common.boundary_conditions import (
    BoundaryConditions,
    FiniteVolumeBoundaryConditionError,
)
from neurde.config.common.discretization import (
    DiscretizationConfig,
    resolve_discretization,
)
from neurde.config.plain import to_plain_dict
from neurde.physics_schemes.base.freestream import freestream_context_from_physics
from neurde.solver.finite_volume.boundaries.resolution import (
    resolve_finite_volume_axis_map,
)


def finalize_case_finite_volume_bc(cfg: DictConfig) -> None:
    """
    Check that the boundary conditions of a finite-volume case resolve to an axis map.

    The function does nothing unless ``case.solver.type`` is ``finite_volume``. The spatial rank
    comes from ``case.physics.parameters.dimension``, else from the spatial grid of
    ``case.discretization``. The resolved map is discarded. A resolution error from
    ``resolve_finite_volume_axis_map`` passes through.

    Args:
        cfg: The composed root config.

    Raises:
        FiniteVolumeBoundaryConditionError: If the case has no ``boundary_conditions``, or no
            spatial rank can be found.
    """
    if OmegaConf.select(cfg, "case.solver.type") != "finite_volume":
        return
    case = cfg.case
    bc = OmegaConf.select(case, "boundary_conditions")
    if bc is None:
        raise FiniteVolumeBoundaryConditionError(
            f"finite-volume case {case.get('id', '?')} requires boundary_conditions"
        )
    boundary_conditions = BoundaryConditions.model_validate(to_plain_dict(bc))
    dimension = OmegaConf.select(case, "physics.parameters.dimension")
    disc = OmegaConf.select(case, "discretization")
    grid_rank = (
        None
        if disc is None
        else len(
            resolve_discretization(
                DiscretizationConfig.model_validate(to_plain_dict(disc))
            ).spatial.require_grid()
        )
    )
    if dimension is None:
        dimension = grid_rank
    if dimension is None:
        raise FiniteVolumeBoundaryConditionError(
            "solver=finite_volume requires case.physics.parameters.dimension or "
            "case.discretization.spatial.grid for BC validation"
        )
    dim = int(dimension)
    if grid_rank is not None and dim > grid_rank:
        raise FiniteVolumeBoundaryConditionError(
            f"solver=finite_volume has no out-of-plane components: physics.parameters.dimension "
            f"is {dim} and the grid has {grid_rank} axes"
        )
    resolve_finite_volume_axis_map(
        boundary_conditions,
        spatial_dim=dim,
        freestream=freestream_context_from_physics(
            to_plain_dict(cfg.case.physics), spatial_dim=dim
        ),
    )


def finalize_case_boundary_conditions(case: DictConfig) -> None:
    """
    Validate the face-first ``boundary_conditions`` of a case.

    A typo, an unknown face type or a missing key is an error here, and the message
    names the face. A case with no ``boundary_conditions`` passes.

    Args:
        case: The composed ``case`` config.
    """
    resolved = OmegaConf.select(case, "boundary_conditions")
    if resolved is None:
        return
    BoundaryConditions.model_validate(to_plain_dict(resolved))


def finalize_composed_case_bc(cfg: DictConfig) -> None:
    """
    Run both boundary-condition checks of a composed config.

    The function needs the root config because the finite-volume check reads
    ``case.solver.type``.

    Args:
        cfg: The composed root config.
    """
    finalize_case_boundary_conditions(cfg.case)
    finalize_case_finite_volume_bc(cfg)

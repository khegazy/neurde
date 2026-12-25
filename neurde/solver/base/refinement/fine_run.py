# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Derive the run of a refined patch from the coarse run.

The fine level is the same fluid on the cells of the padded patch. Two things change:
the grid, and the length that a Reynolds number is measured on. That length is the
length of the coarse box, which the patch's own domain is not. A family adds what else
it needs, such as the boundary and the time step of the patch, to the copy that this
file returns.

The config numbers can be lattice numbers, as in a lattice Boltzmann run under
``units: lattice``. Then the cell and the step of a level are 1, and the lengths of the
patch count its own cells. Each of those cells is ``ratio`` times smaller. Where the
config numbers are physical lengths, the cell of the patch is the coarse cell over the
ratio.

The file is separate because ``LBMSolver`` and ``FiniteVolumeSolver`` both call ``refined_run``
and it needs neither a solver nor a hierarchy.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from neurde.config.run_models import SolverRunConfig
    from neurde.grid.patch import Patch


def uses_lattice_units(run_cfg: SolverRunConfig) -> bool:
    """
    Tell whether the config numbers of a run are lattice numbers.

    Args:
        run_cfg: The run config.

    Returns:
        ``True`` when the case's units are ``lattice``.
    """
    units = run_cfg.simulation.units
    return (units if isinstance(units, str) else units.system) == "lattice"


def refined_run[R: SolverRunConfig](
    run_cfg: R, patch: Patch, *, counted_in_cells: bool
) -> R:
    """
    Copy a run for a padded patch.

    The copy has the cells of the coarse level over the ratio, as many as the padded box
    holds. It measures the Reynolds number on the length of the coarse box, stated or
    not. It is refined by nothing itself.

    Args:
        run_cfg: The coarse run config. It is left unchanged.
        patch: The padded patch of the coarse level.
        counted_in_cells: Whether the numbers of the run are lattice numbers, so that
            the patch counts its own cells. :func:`uses_lattice_units` gives it for a
            family that steps on them.

    Returns:
        A deep copy of *run_cfg* with no ``refinement``, the grid of the patch and its cell.

    Raises:
        ValueError: If the coarse level does not state its grid, length and cell, or if
            its dimension differs from the patch's.
    """
    spatial = run_cfg.simulation.discretization.spatial
    if (
        spatial.type != "provided"
        or spatial.grid is None
        or spatial.resolution is None
        or spatial.length is None
    ):
        raise ValueError(
            "a refined run needs the coarse level's grid, length and cell stated: "
            f"got {spatial}"
        )
    if len(spatial.grid) != patch.dim:
        raise ValueError(
            f"the patch has {patch.dim} dimensions, the coarse level {len(spatial.grid)}"
        )
    lattice = counted_in_cells
    fine = run_cfg.model_copy(deep=True)
    fine.simulation.refinement = None
    fine.simulation.discretization.spatial.resolution = (
        1.0 if lattice else spatial.resolution / patch.ratio
    )
    fine.simulation.discretization.update_from_spatial_grid(list(patch.shape))

    parameters = fine.simulation.physics.parameters
    reference = getattr(parameters, "reference", None)
    if (
        parameters is not None
        and reference is not None
        and "length" in type(reference).model_fields
        and (lattice or reference.length is None)
    ):
        coarse_length = (
            spatial.length[0] if reference.length is None else reference.length
        )
        length = coarse_length * patch.ratio if lattice else coarse_length
        fine.simulation.physics = fine.simulation.physics.model_copy(
            update={
                "parameters": parameters.model_copy(
                    update={
                        "reference": reference.model_copy(update={"length": length})
                    }
                )
            }
        )
    return fine

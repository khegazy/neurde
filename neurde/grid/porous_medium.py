# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The porosity of a homogenized medium, as a fact of the grid.

`PorousMedium` holds the porosity of every cell of this rank's grid. `SpatialGrid` holds
it beside the link frame (`SpatialGrid.porous_medium`). Both are a property of the cell
and fixed before the first step. The file is separate from `neurde.grid.grid` because the
porosity has its own observable spec and its own way to reach a carrier (`publish`).
`SpatialGrid` holds only the result. The context builds it
(`neurde.context.porous_medium`), because reading a rollout file needs the layer above
the grid.

A grid that does not resolve its grains sees each cell as a mix of fluid and solid. The
porosity ``eps`` of the cell is its fluid fraction. Every closure of the medium is a
function of it. Each carrier is given it where it is made (:meth:`PorousMedium.publish`).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from neurde.fields.variables.spec import VariableSpec, observable

if TYPE_CHECKING:
    from neurde.fields import FieldValue


@dataclass(frozen=True, slots=True, eq=False)
class PorousMedium:
    """
    The porosity of every cell of this rank's grid.

    Args:
        porosity: The fluid fraction of each cell, shape ``(1, 1, *local_grid)``. A
            uniform value lies in ``(0, 1]``. A value read from a file lies in
            ``[0, 1]``.
    """

    porosity: torch.Tensor

    @staticmethod
    def variables(D: int) -> tuple[VariableSpec, ...]:
        """
        Return the specs of the variables that the medium declares.

        The porosity is dimensionless, so no unit system converts it.

        Args:
            D: The spatial dimension of the run.

        Returns:
            A tuple with the spec of the ``porosity`` observable.
        """
        return (
            observable(
                "porosity", D, owner="porous_medium", frame_policy="passthrough"
            ),
        )

    def publish(self, observables: Mapping[str, FieldValue]) -> dict[str, FieldValue]:
        """
        Add the porosity to a mapping of observables.

        The mapping keeps its own porosity if the state brought one, as a dataset that
        records it does. Otherwise the porosity of the medium is added, one copy for
        each member of the batch.

        Args:
            observables: The observables by name. A tensor with axes has the batch on
                its first axis.

        Returns:
            A new dict of *observables* with the porosity.
        """
        if "porosity" in observables:
            return dict(observables)
        batch = next(
            (
                value.shape[0]
                for value in observables.values()
                if isinstance(value, torch.Tensor) and value.ndim > 0
            ),
            1,
        )
        return {
            **observables,
            "porosity": self.porosity.expand(batch, *self.porosity.shape[1:]).clone(),
        }

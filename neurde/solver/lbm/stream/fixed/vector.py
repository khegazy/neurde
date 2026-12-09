# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
A stream for populations that are vectors of scalar components.

``VectorStream`` splits each vector-valued population, such as MHD's ``Gmag``, into
scalar components. It streams them with ``StandardStream`` and restacks them.

Only ``get_stream`` builds it. A separate file keeps the scalar stream free of vector
bookkeeping.
"""

from collections.abc import Mapping, Sequence

import torch

from neurde.config.components.solver import LBMSolverConfig
from neurde.context.numeric import Numeric
from neurde.fields import Fields
from neurde.fields.variables.populations import component_labels
from neurde.lattice import Lattice
from neurde.solver.lbm.stream.fixed.standard import StandardStream


class VectorStream(StandardStream):
    """
    The streaming of populations that are vectors of scalar components.

    Some physics advect a population that is a *vector* of shape ``(B, A, Q, *spatial)``
    and not a scalar ``(B, Q, *spatial)``. An example is MHD's ``Gmag``, whose two
    components carry the x and y magnetic field. The lattice shift is identical for every
    component. This operator therefore splits each vector population into its ``A`` scalar
    populations. It streams them with the inherited :class:`StandardStream` machinery and
    restacks them into the vector population.

    Args:
        config: The stream settings.
        lattice: The lattice whose links the populations move along.
        dist_labels: The labels of all populations, scalar and vector.
        tensor_dist_labels: The component count of each vector population, for example
            ``{"Gmag": 2}``. The stream treats a label not listed as a scalar.
        numeric: The device and the precision of the run.
    """

    def __init__(
        self,
        config: LBMSolverConfig,
        lattice: Lattice,
        dist_labels: Sequence[str],
        tensor_dist_labels: Mapping[str, int],
        numeric: Numeric,
    ) -> None:
        self.tensor_dist_labels = dict(tensor_dist_labels)
        # Expand each vector label into per-component scalar labels so the
        # inherited scalar streaming machinery operates on them directly.
        scalar_dist_labels: list[str] = []
        for lbl in dist_labels:
            n_components = self.tensor_dist_labels.get(lbl)
            if n_components is None:
                scalar_dist_labels.append(lbl)
            else:
                scalar_dist_labels.extend(component_labels(lbl, n_components))
        super().__init__(config, lattice, scalar_dist_labels, numeric)

    def forward(self, fields: Fields) -> Fields:
        """
        Stream every collided population of *fields*, vector or scalar, along its link.

        Args:
            fields: The carrier. The method changes its populations in place.

        Returns:
            *fields*.
        """
        dists = fields.dists
        # Split each vector population's collided populations into scalar
        # component populations the inherited forward() can stream.
        for lbl, n_components in self.tensor_dist_labels.items():
            vec_collided = dists[f"{lbl}_collided"]
            for idx, component in enumerate(component_labels(lbl, n_components)):
                dists[f"{component}_collided"] = vec_collided[:, idx]

        fields = super().forward(fields)

        # Restack streamed components into the vector population and drop the
        # temporary scalar component entries.
        for lbl, n_components in self.tensor_dist_labels.items():
            components = component_labels(lbl, n_components)
            dists[lbl] = torch.stack([dists[c] for c in components], dim=1)
            for component in components:
                dists.pop(component, None)
                dists.pop(f"{component}_collided", None)
        return fields

# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The KBC collision whose ``gamma`` a closed form sets, from the entropy.

``KBCClosedForm`` is registered as ``("KBC", "closed_form")``. The KBC collision
(:mod:`neurde.solver.lbm.collisions.kbc.kbc`) splits a departure from equilibrium into a
shear part ``ds`` and a higher-order part ``dh``. It relaxes ``dh`` at the rate
``beta gamma``. The entropy says which ``gamma`` that is [@Bosch2015, Eq. 37]. At the first order in ``ds / f_eq`` and ``dh / f_eq``
([@Bosch2015, Eq. 39]), ``gamma``
is explicit. It uses the two entropic scalar products that the split leaves::

    gamma = 1 / beta - (2 - 1 / beta) <ds|dh> / <dh|dh>

The file stays apart from ``kbc.py`` as one realization, beside the learned ones in
``learned/``. The realization writes ``gamma`` as ``entropic_scale``. The value 2 is BGK,
as for the ``alpha`` of the entropic collision. Only ``collisions.plugins`` imports the
file.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, override

from neurde.config.collisions.kbc.numeric.closed_form import KBCClosedFormCollision
from neurde.fields import Fields
from neurde.solver.lbm.collisions.common.collision_registry import register_collision
from neurde.solver.lbm.collisions.kbc.kbc import KBC

if TYPE_CHECKING:
    from collections.abc import Mapping

    import torch

    from neurde.context.context import NeurdeContext
    from neurde.lattice import Lattice
    from neurde.logging import NeurdeProcessLog


@register_collision("KBC", method="closed_form")
class KBCClosedForm(KBC[KBCClosedFormCollision]):
    """
    The KBC collision whose ``gamma`` a closed-form rule sets from the entropy.

    It reads ``time_scale``, which a training batch does not hold, so it is never
    trained alone; it has nothing to train.

    Args:
        config: The ``collision:`` block. Its ``rule`` and ``bound`` select the
            regularized rule and the contraction bound, and its ``basis`` the frame of
            the stress.
        context: The context of the run.
        logger: The process logger.
        lattices: The lattice of each population, by label. It must hold ``F``.
    """

    def __init__(
        self,
        config: KBCClosedFormCollision,
        *,
        context: NeurdeContext,
        logger: NeurdeProcessLog,
        lattices: Mapping[str, Lattice] | None = None,
    ) -> None:
        super().__init__(config, context=context, logger=logger, lattices=lattices)
        self.regularized = self.config.rule == "regularized"
        self.contraction_bound = self.config.bound == "contraction"

    @override
    def entropic_scale(
        self,
        fields: Fields,
        *,
        features: torch.Tensor | None,
        cells: torch.Tensor | None,
    ) -> None:
        """
        Write ``gamma`` of every cell into ``fields.mesoscopic["entropic_scale"]``.

        The method reads the scalar products ``kbc_shear_ghost`` (``<ds|dh>``) and
        ``kbc_ghost_ghost`` (``<dh|dh>``) and the ``time_scale``, and applies the config's
        rule and bound (:meth:`~KBC.closed_form_gamma`). With a filter or a run mask it
        keeps the acting cells only (:meth:`acting_cells`); the others take the type's
        value (:meth:`~KBC.bounded_gamma`), which differs from the default rule only
        where the bound acts.

        Args:
            fields: The run's fields. The method reads and writes their mesoscopic
                leaves.
            features: Ignored: the method has no network.
            cells: The acting cells, or ``None`` for every cell.
        """
        del features
        meso = fields.mesoscopic
        gamma = self.closed_form_gamma(
            self.gather_acting(meso["kbc_shear_ghost"], cells),
            self.gather_acting(meso["kbc_ghost_ghost"], cells),
            self.gather_acting(meso["time_scale"], cells),
            regularized=self.regularized,
            contraction_bound=self.contraction_bound,
        )
        meso["entropic_scale"] = self.scatter_acting(
            gamma, cells, 0.0 if cells is None else self.bounded_gamma(fields)
        )

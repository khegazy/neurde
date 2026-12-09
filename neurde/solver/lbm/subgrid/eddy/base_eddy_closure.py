# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The interface of a subgrid-scale closure of the lattice Boltzmann solver.

The file defines ``BaseEddyClosure``, a ``TimeScaleClosure`` that adds what the eddies the
grid does not resolve dissipate to the relaxation time of a population.

The registry and every eddy closure import this file, so it sits apart from both. The
registry stores the closures by this type, and the closures subclass it.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from neurde.solver.lbm.subgrid.time_scale_closure import TimeScaleClosure

if TYPE_CHECKING:
    from neurde.config.components.subgrid import EddyConfig
    from neurde.context.numeric import Numeric
    from neurde.lattice import Lattice


class BaseEddyClosure(TimeScaleClosure):
    """
    A subgrid-scale closure: what the eddies the grid does not resolve dissipate.

    The closure adds the dissipation to the relaxation time of a population.

    Args:
        config: The closure type and its settings.
        numeric: The device and the precision of the run.
        lattice: The lattice of the solver. The base class does not read it.
    """

    def __init__(self, config: EddyConfig, numeric: Numeric, lattice: Lattice) -> None:
        del lattice
        super().__init__(numeric)
        self.config = config

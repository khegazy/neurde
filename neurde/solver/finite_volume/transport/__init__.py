# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The transports of a finite-volume solver: the spatial schemes that move its populations.

A transport moves the populations over one step. This package offers the transport contract
(``Transport``, ``StepContext``), the finite-volume ``DugksTransport`` and the
``SemiLagrangianTransport``. The solver imports them from this package.
"""

from neurde.solver.finite_volume.transport.base import StepContext, Transport
from neurde.solver.finite_volume.transport.dugks.transport import DugksTransport
from neurde.solver.finite_volume.transport.semi_lagrangian import (
    SemiLagrangianTransport,
)

__all__ = ["DugksTransport", "SemiLagrangianTransport", "StepContext", "Transport"]

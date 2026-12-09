# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The solver of the finite-volume populations and the parts it steps with.

The parts are the CFL trials, the collide, the transport and the frame map. The transport
moves the populations between cells. The frame map puts the populations in the frame of
each cell.

:class:`~neurde.solver.finite_volume.solver.FiniteVolumeSolver` holds one transport
(:mod:`neurde.solver.finite_volume.transport`). The transport is the DUGKS face flux
(:mod:`neurde.solver.finite_volume.transport.dugks`) or a semi-Lagrangian flux read. DUGKS is the
Discrete Unified Gas-Kinetic Scheme [@Guo2013].
Both transports share the frame machinery of :mod:`neurde.solver.finite_volume.populations`.
"""

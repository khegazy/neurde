# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The parts of a Newton solve that do not depend on what it solves.

The parts serve the Newton solves of a kinetic solver. The driver
(:mod:`~neurde.utils.newton.driver`) is the host loop that runs a per-cell iteration in
chunks and sets the finished cells aside. The direction
(:mod:`~neurde.utils.newton.direction`) is the safeguarded Newton direction. The warm
starts (:mod:`~neurde.utils.newton.warm_start`) carry a solve from one step to the next.
The solves themselves stay with what they solve. They are the maximum-entropy
multipliers of the Levermore closures
(:mod:`neurde.equilibrium_closures.numeric.maxent_solve`) and the entropy root of the
entropic stabilizers (:mod:`neurde.solver.lbm.collisions.entropic.numeric.entropy_root`).
"""

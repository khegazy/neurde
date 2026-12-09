# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The obstacles of a case: geometry, pose, assets, gas transfer and the case set.

The package holds these parts of an obstacle:

- The geometry of each obstacle (`geometry`) and its mesh assets (`mesh_assets`).
- The pose that a checkpoint keeps (`pose`) and the name of its recorded outputs
  (`identity`).
- The state that each solver family adds to a geometry (`bound`, `immersed`).
- The transfer of gas that a moving wall causes (`transfer`).
- The set of obstacles of a case (`case_obstacles`) and the loader that builds it
  (`loader`).
"""

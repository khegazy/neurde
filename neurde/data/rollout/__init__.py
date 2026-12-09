# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The datasets of a recorded rollout: one file, a mixture of files and omitted equilibria.

``NeurdeDataset`` reads the samples of one rollout file, and ``MixtureDataset`` reads
several rollouts as one. ``EquilibriumReconstructor`` recomputes the equilibria that a
rollout did not record, and ``get_dataset`` resolves the file of a simulation and builds
its dataset.
"""

# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Observer-based probes of the finite-volume step.

The package holds scripts that run a finite-volume case in-process and read the step through
``solver.observer``. ``run_case.py`` runs a case and reports where it stops. The probes
``hermite_content.py`` and ``face_pc.py`` log the Hermite content of cells and the
convergence of the face corrector. ``plot_state.py`` plots a saved state against the
exact reference. ``README.md`` gives the commands, and
``tests/solver/finite_volume/test_finite_volume_probes.py`` tests the package.
"""

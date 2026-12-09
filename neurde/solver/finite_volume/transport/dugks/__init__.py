# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The DUGKS transport of a finite-volume solver: the face fluxes of the scheme.

The scheme is that of [@Guo2013], with the face predictor-corrector of
[@Kallikounis2022].

Everything here serves that scheme only. The package holds the MUSCL reconstruction, the face
pass (the interface predictor-corrector and its stencil), the face axes and stencils, the
characteristic face force and the transport. The transport integrates the fluxes over each cell.
"""

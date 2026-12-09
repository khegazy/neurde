# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The subgrid closures of the finite-volume step.

The package holds the viscous time that the eddies, the sensors and the medium add to a
cell (``added``). The models that the lattice step shares with them are in
:mod:`neurde.subgrid`. The viscous force that a homogenized medium needs is in
:mod:`neurde.porous.viscosity`.
"""

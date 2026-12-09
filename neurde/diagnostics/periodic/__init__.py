# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Diagnostics of periodic flow that do not depend on a solver or a case.

The functions here run on initialized tensors, saved HDF5 rollouts and compact snapshot
files. FFT derivatives, shell spectra, correlations and structure functions assume
periodic fields. The package reads rollouts (``analyze``), computes the statistics
(``numerics``) and writes the results (``writers``). ``run`` ties them to the
``analyze_periodic_flow`` task, and ``forecast_metrics`` scores a forecast against its
reference.

The package is separate from the solver and the eval pipeline so that
``neurde.diagnostics.diagnostics``, the ``analyze_periodic_flow`` app and the experiments
import one set of numerics. Solver-integrated vorticity remains in
``neurde.calculators.Vorticity``. The vorticity and the divergence of a periodic field
are in ``neurde.utils.derivatives``. The spectral derivative and the shell spectrum that
the formulas below build on are in ``neurde.utils.spectral``.

Physical convention. The hydrodynamic diagnostics use the constant-density, low-Mach
turbulence convention for the kinetic energy per unit mass::

    K = 0.5 * <u_i u_i>

Here ``<...>`` is the spatial average, and repeated velocity-component indices are
summed. The FFT is unnormalized::

    u_hat_i(m) = sum_x u_i(x) exp(-2 pi i m . x / N)

Parseval's identity then gives::

    K = sum_m 0.5 * |u_hat_i(m)|^2 / V^2

Here ``m`` is the integer wavenumber vector and ``V = prod(grid_shape)``. The shell
energy ``E_n`` is the sum of this Fourier energy over all modes whose integer wavenumber
magnitude satisfies ``round(|m|) = n``. On an isotropic periodic domain of side length
``L``, the physical wavenumber is ``kappa_n = n * 2 pi / L``. The continuum spectrum is
approximately::

    E(kappa_n) ~= E_n / Delta kappa,  Delta kappa = 2 pi / L,
    K ~= sum_n E(kappa_n) Delta kappa = sum_n E_n

The tests use this shell-sum convention. With the zero shell included, ``sum_n E_n``
equals ``0.5 * <u_i u_i>`` up to roundoff.

For 2D hydrodynamic turbulence, the second inviscid quadratic invariant is the
enstrophy::

    Omega = 0.5 * <omega^2>,  omega = d_x u_y - d_y u_x

The 2D dual-cascade diagnostics use the Kraichnan--Batchelor predictions [@Kraichnan1967]. The inverse
energy cascade has ``E(k) ~ epsilon^(2/3) k^(-5/3)``. The direct enstrophy cascade has
``E(k) ~ beta^(2/3) k^(-3)``. Here ``epsilon`` is the energy-transfer rate and ``beta``
is the enstrophy-transfer rate. In 3D, the diagnostics do not use the 2D
enstrophy-cascade interpretation. The default hydrodynamic inertial-range guide is the
Kolmogorov ``k^(-5/3)`` energy-spectrum scaling.

References:
    - [@Pope2000]
    - [@Frisch1995]
    - [@Davidson2015]
    - [@Kraichnan1967]
    - [@Boffetta2012]
    - [@Benzi1993]
    - [@Dorschner2016]
    - [@Buzzicotti2021]
    - [@Dellar2002]
"""

from __future__ import annotations

from neurde.diagnostics.periodic.analyze import (
    analyze_rollout,
    analyze_rollout_inertial_spectra,
    analyze_rollout_structure_functions,
    analyze_rollout_two_dimensional_cascade_spectra,
    analyze_rollout_two_point_correlations,
)
from neurde.diagnostics.periodic.numerics import (
    append_balance_statistics,
    derivative_shape_statistics,
    field_statistics,
    flow_energy_spectra,
    inertial_range_statistics,
    infer_spectrum_family,
    kinetic_energy,
    kolmogorov_normalized_spectrum,
    local_structure_exponents,
    longitudinal_structure_functions,
    palinstrophy_from_vorticity,
    shell_energy_spectrum,
    shell_enstrophy_spectrum,
    snapshot_diagnostics,
    strain_rate_tensor,
    two_dimensional_cascade_spectra,
    two_dimensional_cascade_statistics,
    two_point_correlation,
    velocity_statistics,
    viscous_statistics,
    vortex_stretching,
)
from neurde.diagnostics.periodic.run import run_periodic_flow_analysis
from neurde.diagnostics.periodic.writers import (
    write_correlation_outputs,
    write_flow_energy_spectrum_outputs,
    write_inertial_spectrum_outputs,
    write_outputs,
    write_statistics_csv,
    write_structure_outputs,
    write_two_dimensional_cascade_outputs,
)

__all__ = [
    "analyze_rollout",
    "analyze_rollout_inertial_spectra",
    "analyze_rollout_structure_functions",
    "analyze_rollout_two_dimensional_cascade_spectra",
    "analyze_rollout_two_point_correlations",
    "append_balance_statistics",
    "derivative_shape_statistics",
    "field_statistics",
    "flow_energy_spectra",
    "infer_spectrum_family",
    "inertial_range_statistics",
    "kinetic_energy",
    "kolmogorov_normalized_spectrum",
    "local_structure_exponents",
    "longitudinal_structure_functions",
    "palinstrophy_from_vorticity",
    "run_periodic_flow_analysis",
    "shell_energy_spectrum",
    "shell_enstrophy_spectrum",
    "snapshot_diagnostics",
    "strain_rate_tensor",
    "two_dimensional_cascade_spectra",
    "two_dimensional_cascade_statistics",
    "two_point_correlation",
    "velocity_statistics",
    "viscous_statistics",
    "vortex_stretching",
    "write_correlation_outputs",
    "write_flow_energy_spectrum_outputs",
    "write_inertial_spectrum_outputs",
    "write_outputs",
    "write_statistics_csv",
    "write_structure_outputs",
    "write_two_dimensional_cascade_outputs",
]

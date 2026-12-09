# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Hold the fixed numerical-policy constants of the LBM, finite-volume and lattice code.

These constants are shared algorithm defaults and thresholds. Import the constant for a
role and do not write a local literal for the same role. A configurable override (a
solver attribute, or a YAML ``atol`` or ``rtol``) still wins at run time. The value here
is the canonical default and the record of the policy.

A positivity or thermodynamic clamp that only keeps a value non-negative uses
``Numeric.floor``. A roundoff or safe-divide guard uses ``Numeric.eps``. The run's
:class:`~neurde.context.numeric.Numeric` is ``self.numeric`` on anything built with the
context. A free tensor kernel with no ``Numeric`` takes the guard from its input tensor,
with :func:`~neurde.utils.tensor.dtype_tiny` or :func:`~neurde.utils.tensor.dtype_eps`. A
fixed absolute floor for those jobs fights conservation and differs across dtypes.

The module is a separate file that imports nothing, so a module of any layer can import
it without a cycle. The configurable knobs stay in YAML and in the Pydantic models.

The file has six sections:

- Face-PC and residual policy: the accept and reject thresholds that are not machine
  floors.
- Related defaults: the fixed algorithm defaults that are not case YAML.
- I/O: the payload caps for the local coarse-grain HDF5 reads. They are not case YAML.
- Lattice and pressure-ingestion policy: the guards of the units, the normalization and
  the lattice.
- Interpolated streaming: the tolerances and limits of the streaming kernels.
- Continuum IBM and one-sided MLS: the thresholds and solver tolerances of the immersed
  boundary.
"""

from __future__ import annotations

# ---------------------------------------------------------------------------
# Face-PC / residual policy (not dtype floors)
# ---------------------------------------------------------------------------

# Trial accept (``FiniteVolumeTimeStepping.bad_state_mask``): overflow-scale observables a
# finite trial can still carry, refused before the next step turns them into
# ``inf``; discrete-frame guards, not continuum physics boxes.
TRIAL_SINGULAR_TEMP_OVERFLOW = 1.0e12
TRIAL_SINGULAR_DENSITY_OVERFLOW = 1.0e20
TRIAL_SINGULAR_SPEED_OVERFLOW = 1.0e20

# ---------------------------------------------------------------------------
# Related defaults (fixed policy; not case YAML)
# ---------------------------------------------------------------------------

# Relaxation-time floor of a pressure outlet's face node (lattice ``tau = 1/2 + nu / c_s^2``).
# Below ``tau ~ 0.506`` an inlet-outlet channel closed by the outlet's non-equilibrium
# extrapolation grows a grid-scale mode (+0.007 .. +0.02 per step at ``tau = 0.5006``, flows
# of 0.1 .. 0.3 ``c_s``); one node collided at ``tau >= 0.55`` stops it (``0.52`` does not,
# ``0.53``-``0.54`` is marginal) and costs a shear-viscosity step on that node only.
# Default of ``PressureOutlet(tau_floor=...)``;
# ``docs/lattice-boltzmann/domain-boundaries.qmd``, "Pressure outlet".
PRESSURE_OUTLET_TAU_FLOOR = 0.55

# Classical ELBM H-equality root is strictly over-relaxed: ``α > 1``.
# Search / NR projection uses ``ELBM_OVERRELAX_ALPHA + machine_eps``
# [@Ansumali2002]. Not a dataset box.
# Applied: numeric entropic NR; ``elbm_alpha_min`` in entropy_root.py.
ELBM_OVERRELAX_ALPHA = 1.0

# ELBM mirror parameter that recovers BGK: ``f + α(f_eq - f)`` with ``α = 2``.
# Applied: non-finite ``α`` stand-in in entropy-root H / domain checks;
#   NR fallback when the isoentropy root is not found; also the usual
#   ``alpha_init`` / ``α_max`` fallback elsewhere.
ELBM_BGK_ALPHA = 2.0

# What the stabilizer is asked to resolve of the isoentropy root ``alpha``, and where its
# series stands in for the root. ``G(alpha) = H(f + alpha (feq - f)) - H(f)`` is ``O(S2)`` with
# ``S2 = sum (feq - f)^2 / feq``, computed from ``O(1)`` entropies and conserved moments that
# are zero only to rounding, so Newton on it resolves ``alpha`` to about ``eps / S2``. The
# cubic series ``2 - S3 / (3 S2)`` uses only ``S2`` and ``S3`` and is exact to ``O(e^2)``
# (1e-6 at ``e = 1e-2``). Below ``S2 = eps / ELBM_ALPHA_PRECISION`` the series is used; the
# bound ``ELBM_SERIES_S2_MAX`` keeps it from taking over the strongly nonequilibrium cells in
# a low precision. Applied: ``entropy_alpha`` in entropy_root.py.
ELBM_ALPHA_PRECISION = 1e-8
ELBM_SERIES_S2_MAX = 1e-4

# Bouzidi ``link_fraction`` of an extrusion (a finite cylinder, an airfoil of finite
# span): slack added to ``L/2`` when testing whether a lateral-wall hit lies inside the
# axial caps (lattice-length coordinates). Not a dtype floor — parametric ``z_hit`` error
# after the quadratic step can exceed ``finfo.eps`` at O(10²) index magnitudes.
# Applied: ``ball_crossing`` and ``polygon_crossing`` in obstacles/crossing.py.
BOUZIDI_CAP_SLACK = 1.0e-9

# Longest relaxation time of a finite-volume cell in a vacuum, in crossing times: the time the
# fastest node of the cell takes to cross one cell (``min(spacing) / max |node velocity|``,
# the CFL step's own speed). A vacuum is collisionless at ``tau = mu / p``, which grows
# without bound as ``p -> 0``; the closure cannot hold the free-streaming gas and the
# near-vacuum cells heat at ~10 % a step and cut the step by 8 to 10 times, for
# no gain (docs/notes/plans/collisionless_vacuum_and_multiscale_kinetics.md).
# Applied: ``FiniteVolumeCollision.tau`` in the cells of ``finite_volume.vacuum_density``.
VACUUM_RELAXATION_CROSSINGS = 1.0

# The patience of a finite-volume rollout, when the case's ``solver`` block leaves
# ``stall_cfl_ratio`` and ``stall_steps`` unset. A step on a CFL number under
# ``STALL_CFL_RATIO`` of the configured one counts toward the stall, and
# ``STALL_STEPS`` of them in a row end the run (``solver_stopped:cfl_stalled``). The
# CFL number creeps up by 1.05 per accepted step, so 1000 steps is about seven times
# the 142 that it needs to climb back from ``1e-3`` of its base.
# Applied: ``AbortControls.for_dtype`` (``neurde/solver/finite_volume/run_validation.py``).
STALL_CFL_RATIO = 1e-3
STALL_STEPS = 1000

# Default proportional gain ``G`` for Bassenne constant-energetics linear forcing
# when YAML omits ``gain``. [@Denev2026] adopt ``G = 6.7`` as the compromise between
# early-transient stability and target-TKE tracking in the controller of [@Bassenne2016].
# Still overridable via ``forcing_term.gain``.
# Applied: ``LinearForcingTerm`` and ``hit_forced_statistics`` CLI default.
FORCING_BASSENNE_DEFAULT_GAIN = 6.7

# ---------------------------------------------------------------------------
# I/O
# ---------------------------------------------------------------------------

# Uncompressed input payload cap per local coarse-grain HDF5 hyperslab.
# Output datasets stay T=1-chunked; this only enlarges the read / compute
# window. Applied: ``neurde.data.coarse_graining.schedule``.
COARSE_GRAIN_ASYNC_STORE_INPUT_BYTES = 512 * 1024 * 1024

# Device memory one EquilibriumReconstructor keeps of the equilibria it has rebuilt (with the
# observables they were rebuilt from), for the next batch that holds the same time step: a rollout
# window of k steps asks for every step k times. The oldest entries go first.
# Applied: ``neurde.data.rollout.equilibrium_reconstruction``.
EQUILIBRIUM_CACHE_BYTES = 1024 * 1024 * 1024

# ---------------------------------------------------------------------------
# Lattice / pressure-ingestion policy (units + normalization)
# ---------------------------------------------------------------------------

# WARN threshold on the ingested pressure-fluctuation magnitude relative to
# the reference level: rms(p - p_ref)/|p_ref| above this is not O(Ma^2) and
# usually means a wrong/contaminated p_ref or a wrong regime flag.
# Applied: ``neurde.normalization`` offset-normalize path.
PRESSURE_FLUCTUATION_WARN_RATIO = 0.1

# Refusal guard on absolute-pressure ingestion, in units of the input dtype's
# own resolution: when rms(p - p_ref)/|p_ref| <= GUARD * eps(dtype), the
# fluctuation sits at or below one ulp of the stored absolute level, so it was
# already destroyed when the field was written and the run errors out.
# Dtype-relative, not dtype-conditional: the ulp at |p_ref| is eps(dtype)*|p_ref|
# in EVERY float width, so the same ratio test applies to float64 input (guard
# ~7.1e-15) exactly as it does to float32 (~3.8e-6). A wider dtype moves the
# threshold, it does not remove the failure mode.
# Applied: ``neurde.normalization`` offset-normalize path.
PRESSURE_FLUCTUATION_RESOLUTION_GUARD = 32.0

# Existence bound on any lattice-frame velocity magnitude: discrete populations
# cannot represent |u| >= sqrt(3) on the standard lattices (D1Q3 realizability).
# Applied: convection-velocity resolvers (``neurde/solver/base/convection_reference.py``).
LATTICE_VELOCITY_EXISTENCE_BOUND = 3.0**0.5

# Internal pipeline invariant: simulation checkpoint resume
# compares characteristic_scales / reference_offsets with ``math.isclose``;
# startup validation uses the same rtol for Reynolds roundtrip. Calibrated for
# the fp64 normalization metadata path (Python-float scales/offsets), not
# lattice tensor dtype — revisit if fp32 units/checkpoints are supported.
UNITS_PIPELINE_INVARIANT_RTOL = 1e-12
# The grid spacing over the Kolmogorov length at which the lattice Boltzmann equation
# reproduces the low-order statistics of a pseudo-spectral reference ([@Peng2010, Eq. 29];
# measured on decaying isotropic turbulence with the MRT collision). Applied: the default
# of ``OptimalDerivationConfig.kolmogorov_spacing`` and ``neurde.units.error_models``.
KOLMOGOROV_SPACING = 1.0
# Pure relative compare (no absolute floor) on stored signature scalars.
# Applied: ``neurde.units.table.Units.matches``.
UNITS_SIGNATURE_COMPARE_ATOL = 0.0

# ---------------------------------------------------------------------------
# Interpolated streaming
# ---------------------------------------------------------------------------

# The B-spline prefilter (the inverse of the sampled spline, which turns samples into
# spline coefficients) has taps that fall off geometrically, 0.27 per node for a cubic
# and 0.43 for a quintic. It is cut where a tap, relative to the central one, drops below
# ``max(numeric.eps, SPLINE_PREFILTER_TOLERANCE)``. 1e-10 is below the error of the spline
# itself (under 1e-9 per shift for a quintic at 46 points per wavelength, about 1e-6 for a
# cubic), so the truncation is never the error that matters, and it keeps 18 taps either
# side of the centre for the cubic and 28 for the quintic. The run's eps is the floor
# when its precision is coarser: a float32 run keeps a quarter fewer taps (30 and 46).
# The taps are what one constant shift is composed of, and the distance in cells within
# which a cell next to an interface or a face leaves the spline for Lagrange
# (``StandardStream.spline_cells``); the filter a medium's stream applies to the field is
# the exact one, in the Fourier domain, whose tail past the taps is below this.
# Applied: ``kernel_from_config`` in ``solver/lbm/stream/interpolation.py``.
SPLINE_PREFILTER_TOLERANCE = 1.0e-10

# The highest degree of an interpolation stencil that cannot be centred on its departure
# point. A link's departure point is interpolated from cells of its own medium only, so
# where the link meets the end of that medium (an interface, an open face) the stencil
# leans to one side of the point. The factor ``|H|`` that one pull gives a Fourier mode
# is at most 1 for a centred Lagrange stencil of any degree, and for a leaning one at
# most 1.00 at degree 1 and 2, 1.18 at degree 3, 1.63 at degree 4 and 2.5 at degree 5
# (every shape the stream can build, in a probe that is not part of the repository):
# a mode with a factor above one grows every step, slowly enough to start from
# rounding error and be missed in a uniform medium, and an interface that injects
# grid-scale content makes it visible (a pulse over a density interface at n = 1.3
# grows to 1e4 with a degree 5 kernel, and stays at 1.1 of its own with a cubic).
# Applied: ``StandardStream.link_pulls`` in
# ``solver/lbm/stream/fixed/standard.py``.
CUT_STENCIL_DEGREE = 2

# A cell's link scale n = c / c_s is the ratio of two authored speeds, so an integer n
# arrives as 2.0000000000000004 and a float32 run's as 2.0000002. A scale within this
# relative distance of an integer is that integer, whose links stream by whole cells
# (`MediumLinks.split`); a scale further from one has a fraction, which the
# kernel interpolates.
# A millionth is above the coarsest precision's rounding (float32 eps 1.2e-7) and far
# below any distinct physical speed. An acoustic interface is a case length over the
# cell's, rounded the same way: within this of a cell of a node it is on the node
# (`LayerGrid.of` in ``physics/acoustic/medium.py``).
LINK_SCALE_INTEGER_TOLERANCE = 1.0e-6

# Two layers of an acoustic medium meet without an interface where one ends at the value
# the next starts at (`MediumGrid.rasterize` in ``physics/acoustic/medium.py``). The two are
# authored, so a start computed another way than the end before it (``2 * c`` against
# ``2c`` written out) lands an ulp or a few away; a relative difference within this is the
# same value. Not an interface, it keeps its stencils whole: as an interface of R ~ 1e-16
# it cut them and moved a point source over a ramp by 0.6 %. A millionth is above the
# coarsest precision's rounding (float32 eps 1.2e-7) and far below any physical contrast.
MEDIUM_CONTINUITY_TOLERANCE = 1.0e-6

# ---------------------------------------------------------------------------
# Continuum IBM / one-sided MLS (Bhalla Problem D)
# ---------------------------------------------------------------------------

# Compare delta-kernel ``support`` to integer layer counts (linear MLS needs
# two fluid layers → upgrade window to ``peskin_4`` when support < 2).
# Applied: ``neurde.ibm.mls.build_mls_stencil``, ``neurde.ibm.dd``.
MLS_KERNEL_SUPPORT_SLACK = 1.0e-12

# Normal-equation condition number above which MLS falls back to Shepard on
# the fluid half-space stencil.
MLS_SHEPARD_COND_MAX = 1.0e10

# Quadratic penalty on ``‖PᵀΨ − p₀‖²`` in Bhalla Case 4 (empty equality+bound
# set). Applied: ``continuum_ibm.mls._solve_problem_d_infeasible_penalty``.
MLS_PROBLEM_D_PENALTY_MU = 1.0e8

# Post-check slack on box constraints after SciPy trust-constr / SLSQP on the
# float64 Problem D path (solvers can sit slightly outside the box).
MLS_PROBLEM_D_SOLVER_BOUND_SLACK = 1.0e-9

# Accept SLSQP retry when ``‖PᵀΨ − p₀‖`` is below this on the float64 path
# (trust-constr can fail while SLSQP still meets moments to this scale).
MLS_PROBLEM_D_MOMENT_NORM_ATOL = 1.0e-8

# BVLS ``lsq_linear`` cost below this ⇒ equality+bound set treated as nonempty
# on the float64 Problem D path.
MLS_PROBLEM_D_FEASIBILITY_COST_ATOL = 1.0e-18

MLS_PROBLEM_D_TRUST_GTOL = 1.0e-12
MLS_PROBLEM_D_TRUST_XTOL = 1.0e-12
MLS_PROBLEM_D_TRUST_BARRIER_TOL = 1.0e-10
MLS_PROBLEM_D_TRUST_MAXITER = 3000

MLS_PROBLEM_D_SLSQP_FTOL = 1.0e-14
MLS_PROBLEM_D_SLSQP_MAXITER = 2000

MLS_PROBLEM_D_LBFGS_FTOL = 1.0e-15
MLS_PROBLEM_D_LBFGS_GTOL = 1.0e-12
MLS_PROBLEM_D_LBFGS_MAXITER = 2000

__all__ = [
    "TRIAL_SINGULAR_TEMP_OVERFLOW",
    "TRIAL_SINGULAR_DENSITY_OVERFLOW",
    "TRIAL_SINGULAR_SPEED_OVERFLOW",
    "PRESSURE_OUTLET_TAU_FLOOR",
    "ELBM_OVERRELAX_ALPHA",
    "ELBM_ALPHA_PRECISION",
    "ELBM_BGK_ALPHA",
    "ELBM_SERIES_S2_MAX",
    "BOUZIDI_CAP_SLACK",
    "SPLINE_PREFILTER_TOLERANCE",
    "CUT_STENCIL_DEGREE",
    "LINK_SCALE_INTEGER_TOLERANCE",
    "MEDIUM_CONTINUITY_TOLERANCE",
    "VACUUM_RELAXATION_CROSSINGS",
    "STALL_CFL_RATIO",
    "STALL_STEPS",
    "FORCING_BASSENNE_DEFAULT_GAIN",
    "COARSE_GRAIN_ASYNC_STORE_INPUT_BYTES",
    "EQUILIBRIUM_CACHE_BYTES",
    "PRESSURE_FLUCTUATION_WARN_RATIO",
    "PRESSURE_FLUCTUATION_RESOLUTION_GUARD",
    "LATTICE_VELOCITY_EXISTENCE_BOUND",
    "UNITS_PIPELINE_INVARIANT_RTOL",
    "KOLMOGOROV_SPACING",
    "UNITS_SIGNATURE_COMPARE_ATOL",
    "MLS_KERNEL_SUPPORT_SLACK",
    "MLS_SHEPARD_COND_MAX",
    "MLS_PROBLEM_D_PENALTY_MU",
    "MLS_PROBLEM_D_SOLVER_BOUND_SLACK",
    "MLS_PROBLEM_D_MOMENT_NORM_ATOL",
    "MLS_PROBLEM_D_FEASIBILITY_COST_ATOL",
    "MLS_PROBLEM_D_TRUST_GTOL",
    "MLS_PROBLEM_D_TRUST_XTOL",
    "MLS_PROBLEM_D_TRUST_BARRIER_TOL",
    "MLS_PROBLEM_D_TRUST_MAXITER",
    "MLS_PROBLEM_D_SLSQP_FTOL",
    "MLS_PROBLEM_D_SLSQP_MAXITER",
    "MLS_PROBLEM_D_LBFGS_FTOL",
    "MLS_PROBLEM_D_LBFGS_GTOL",
    "MLS_PROBLEM_D_LBFGS_MAXITER",
]

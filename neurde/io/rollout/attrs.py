# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The names of the run-level attributes of a rollout file.

These are the accepted steps, the stop reason, the dimension, the solver, the schema
version, the identity key, the rollout status and its step counts, the units, the
domain decomposition, the time stride of a coarse-grained file, the pressure convention,
the discretization, the reference attributes and the layout profile. The reader in
`read/grouped.py` imports the names, and so do
`run_attributes.py`, `finalize.py` and `schema.py`. The writers of both backends reach
them through `run_attributes.py` and `finalize.py`. A backend never defines a name that
the other must repeat.

The file does not hold every attribute name. `lattice_metadata.py` holds the lattice
names.
"""

from __future__ import annotations

# The run summary keys, as `RolloutStatistics` names them.
ACCEPTED_STEPS_ATTR = "accepted_steps"
STOP_REASON_ATTR = "stop_reason"
TIME_SLOTS_USED_ATTR = "time_slots_used"

# The physics dimension of the run (`SpatialGrid.physical_dimension`). It can be below
# the rank of the grid, as for 1-D physics on a 2-D strip, and above it, as for an MHD
# wave with out-of-plane components. A reader draws `min(this, rank of the grid)` axes.
PHYSICAL_DIMENSION_ATTR = "physical_dimension"

# Which solver family wrote the file (`SOLVER_REGISTRY` key: "lbm" or "finite_volume"). A reader
# asks the file and does not guess from the observables that it holds.
SOLVER_ATTR = "neurde_solver"

# The schema contract a file was written under, and the identity that produced it
# (`neurde.io.rollout.schema`).
SCHEMA_VERSION_ATTR = "schema_version"
IDENTITY_KEY_ATTR = "identity_key"

# How far the run got and how it ended: ``complete``, ``interrupted`` or ``failed``, the
# last step of the whole run on disk, and the length of the segment that wrote the file
# and of the whole run (`run_attributes.py`). A resume and the ParaView sidecar read them.
ROLLOUT_STATUS_ATTR = "neurde_rollout_status"
LAST_COMPLETED_STEP_ATTR = "neurde_last_completed_step"
SEGMENT_PRED_LENGTH_ATTR = "neurde_segment_pred_length"
TOTAL_PRED_LENGTH_ATTR = "neurde_rollout_total_pred_length"

# The unit system of the run and the characteristic scales that its conversion was built
# from (`NeurdeContext.units_metadata`).
UNITS_ATTR = "units"
CHARACTERISTIC_SCALES_ATTR = "characteristic_scales"

# The layout of the domain decomposition, as YAML. The HDF5 writer stamps it when the run
# splits the grid between ranks.
DOMAIN_DECOMPOSITION_ATTR = "domain_decomposition"

# The factor by which a coarse-grained file thins the time axis of its source.
TIME_STRIDE_ATTR = "time_stride"

# The resolved `ScaleReport`, as JSON. The attribute name is part of the file format.
NORMALIZATION_PLAN_ATTR = "normalization_plan"

# The convention that the ``pressure`` observable of the file follows. It is a property
# of the physics and not of the discretization:
#
# - ``"fluctuation_referenced"``: the physics subtracted the lattice background, and the
#   denormalization added any physical ambient level ``p_ref`` back. Weakly compressible
#   isothermal and acoustic physics use it. [@Xiao2025, Eq. 22] defines it for the
#   acoustic case.
# - ``"absolute"``: pressure is a thermodynamic state variable, and nothing was
#   subtracted. Compressible physics uses it.
#
# The file does not archive the subtracted background constant, on purpose. The constant
# is ``cs^2 * rho0`` in lattice units, so it moves with the grid resolution and does not
# describe the physics. It exists only for the athermal fluctuation-referenced physics.
# Code that needs a physical reference level uses the single resolved
# ``pressure_reference`` of the physics.
PRESSURE_CONVENTION_ATTR = "pressure_convention"

# The discretization of the run, as JSON (`discretization_metadata.py`).
DISCRETIZATION_ATTR = "discretization"

# What a reference solution needs to find the case that wrote the file
# (`reference_metadata.py` writes them, `read/reference.py` reads them). ``group`` is the
# group of the case, ``case_id`` its name in the group and ``gamma`` the specific heat
# ratio.
GROUP_ATTR = "group"
CASE_ID_ATTR = "case_id"
GAMMA_ATTR = "gamma"

# The layout profile of the file, ``single`` or ``paired`` (`layout.py`).
LAYOUT_PROFILE_ATTR = "layout_profile"

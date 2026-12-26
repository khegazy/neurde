# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The building blocks of a run: fields, grid, lattice, units and context.

A user reads them from a solver and rarely builds them. They are the types that the
other facades take and return.

``neurde.public`` lists the names. Each one imports from this module, and the module that
defines it is free to move.
"""

from __future__ import annotations

from neurde.context.context import NeurdeContext
from neurde.context.identity import Identity
from neurde.context.numeric import Numeric
from neurde.context.reload import Reload
from neurde.fields import Fields
from neurde.fields.carrier import PartitionView
from neurde.fields.recording import RecordingPayload, RecordPolicy
from neurde.fields.staging import StagingPool, StagingSlot
from neurde.fields.variables.catalog import VariableCatalog
from neurde.fields.variables.registry import Variables
from neurde.fields.variables.spec import NotDeclared, VariableSpec
from neurde.grid.grid import SpatialGrid
from neurde.grid.link_frame import LinkFrame
from neurde.grid.patch import Patch
from neurde.grid.time import TimeAxis
from neurde.kinetic.contracts import GradPopulationContract
from neurde.kinetic.gauge import FixedGauge, Gauge
from neurde.kinetic.moments import Moment, Term
from neurde.kinetic.populations import (
    FiniteVolumePopulation,
    FiniteVolumePopulationModel,
    LBMPopulation,
    LBMPopulationModel,
    Population,
    PopulationModel,
)
from neurde.lattice import VelocitySet, velocity_set
from neurde.lattice.lattice import Lattice
from neurde.lattice.velocity_set import DynamicWeights
from neurde.normalization.scheme import (
    NORMALIZATION_REGISTRY,
    InvertibleNormalization,
    Normalization,
    register_normalization,
)
from neurde.normalization.units_norm import conversion_factor
from neurde.units.conversion import ConversionFactors
from neurde.units.dimension import UnitDimension
from neurde.units.flow_reference import FlowReference
from neurde.units.optimal import (
    ObstacleSpeeds,
    OptimalScalesResult,
    bgk_stable_tau,
)
from neurde.units.scale_report import ScaleReport
from neurde.units.similarity import SimilarityParameters
from neurde.units.system import UnitSystem
from neurde.units.table import UnitEntry, Units
from neurde.units.tolerances import ToleranceConfig
from neurde.units.validation import (
    CheckResult,
    NormalizationValidationError,
    ValidationReport,
)
from neurde.utils.cell_set import CellSet
from neurde.utils.tensor import tensor_to_numpy

__all__ = [
    "CellSet",
    "CheckResult",
    "ConversionFactors",
    "DynamicWeights",
    "Fields",
    "FiniteVolumePopulation",
    "FiniteVolumePopulationModel",
    "FixedGauge",
    "FlowReference",
    "Gauge",
    "GradPopulationContract",
    "Identity",
    "InvertibleNormalization",
    "LBMPopulation",
    "LBMPopulationModel",
    "Lattice",
    "LinkFrame",
    "Moment",
    "NORMALIZATION_REGISTRY",
    "NeurdeContext",
    "Normalization",
    "NormalizationValidationError",
    "NotDeclared",
    "Numeric",
    "ObstacleSpeeds",
    "OptimalScalesResult",
    "PartitionView",
    "Patch",
    "Population",
    "PopulationModel",
    "RecordPolicy",
    "RecordingPayload",
    "Reload",
    "ScaleReport",
    "SimilarityParameters",
    "SpatialGrid",
    "StagingPool",
    "StagingSlot",
    "Term",
    "TimeAxis",
    "ToleranceConfig",
    "UnitDimension",
    "UnitEntry",
    "UnitSystem",
    "Units",
    "ValidationReport",
    "VariableCatalog",
    "VariableSpec",
    "Variables",
    "VelocitySet",
    "bgk_stable_tau",
    "conversion_factor",
    "register_normalization",
    "tensor_to_numpy",
    "velocity_set",
]

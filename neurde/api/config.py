# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The configuration of a case and a run, as the models that a composed config becomes.

A project reads a case with ``SimulationConfig`` and ``NeurdeRunConfig``. The blocks of a case
that belong to one concept are in the facade of that concept.

``neurde.public`` lists the names. Each one imports from this module, and the module that
defines it is free to move.
"""

from __future__ import annotations

from neurde.config.common.discretization import (
    DiscretizationConfig,
    OptimalDerivationConfig,
    SpatialDiscretizationConfig,
    TemporalDiscretizationConfig,
)
from neurde.config.common.lattice import LatticeConfig
from neurde.config.common.normalization import (
    NORMALIZATION_CONFIGS,
    BatchNormalizationConfig,
    MeanCenterStdConfig,
    NoNormalizationConfig,
    NormalizationConfig,
    NormalizationConfigBase,
    RobustAsinhConfig,
)
from neurde.config.common.units import (
    CharacteristicScalesConfig,
    FundamentalUnitsConfig,
    UnitsConfig,
)
from neurde.config.components.assets import AssetSpec
from neurde.config.components.augmentation import GeometricAugmentationConfig
from neurde.config.components.plots import (
    FigureOutputConfig,
    PlotCorrelationMatrixConfig,
    PlotForecastConfig,
    PlotRolloutConfig,
    PlotRolloutStaticConfig,
    PlotsConfig,
    PlotSimulateCellMapsConfig,
    PlotSimulateConfig,
    PlotTrainingConfig,
    PlotVideoConfig,
    RolloutPlotsConfig,
)
from neurde.config.components.precision import PrecisionConfig
from neurde.config.components.refinement import PatchConfig
from neurde.config.project import Project
from neurde.config.run_models import NeurdeRunConfig, SolverRunConfig
from neurde.config.simulation_models import SimulationConfig
from neurde.config.tracks import (
    Track,
    TrackKind,
    build_track,
    kind_from_function,
    library_kinds,
    register_track,
)
from neurde.config.variants import Subset, Variants

__all__ = [
    "AssetSpec",
    "BatchNormalizationConfig",
    "CharacteristicScalesConfig",
    "DiscretizationConfig",
    "FigureOutputConfig",
    "FundamentalUnitsConfig",
    "GeometricAugmentationConfig",
    "LatticeConfig",
    "MeanCenterStdConfig",
    "NORMALIZATION_CONFIGS",
    "NeurdeRunConfig",
    "NoNormalizationConfig",
    "NormalizationConfig",
    "NormalizationConfigBase",
    "OptimalDerivationConfig",
    "PatchConfig",
    "PlotCorrelationMatrixConfig",
    "PlotForecastConfig",
    "PlotRolloutConfig",
    "PlotRolloutStaticConfig",
    "PlotSimulateCellMapsConfig",
    "PlotSimulateConfig",
    "PlotTrainingConfig",
    "PlotVideoConfig",
    "PlotsConfig",
    "PrecisionConfig",
    "Project",
    "RobustAsinhConfig",
    "RolloutPlotsConfig",
    "SimulationConfig",
    "SolverRunConfig",
    "SpatialDiscretizationConfig",
    "Subset",
    "TemporalDiscretizationConfig",
    "Track",
    "TrackKind",
    "UnitsConfig",
    "Variants",
    "build_track",
    "kind_from_function",
    "library_kinds",
    "register_track",
]

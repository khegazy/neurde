# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The solvers and their config.

A solver family registers with ``register_solver``. A solver runs a case and records
the rollout.

``neurde.public`` lists the names. Each one imports from this module, and the module that
defines it is free to move.
"""

from __future__ import annotations

from neurde.config.components.model import ModelConfig
from neurde.config.components.solver import (
    SOLVER_CONFIGS,
    FiniteVolumeSolverConfig,
    InterpolationKernelConfig,
    LBMSolverConfig,
    SolverConfig,
    SolverConfigBase,
    SurrogateSolverConfig,
)
from neurde.config.components.surrogate import (
    SURROGATE_MODEL_CONFIGS,
    BlockCNNSurrogateModelConfig,
    CNOSurrogateModelConfig,
    ConvolutionalSurrogateModelConfig,
    FNOSurrogateModelConfig,
    InputMap,
    KineticTransformerSurrogateModelConfig,
    NetworkSurrogateModelConfig,
    OutputScale,
    Representation,
    SurrogateModelConfig,
    SurrogateModelConfigBase,
    TransformerSurrogateModelConfig,
    UNetSurrogateModelConfig,
    VanillaTransformerSurrogateModelConfig,
)
from neurde.config.finite_volume_policy_models import (
    DugksFacePCConfig,
    DugksReconstructionConfig,
    DugksTransportConfig,
    SemiLagrangianTransportConfig,
    StageSchemeConfig,
    TransportConfig,
)
from neurde.kinetic.contracts import NodeFrame
from neurde.simulation.cell_maps import CellMapProducer
from neurde.simulation.conservation import (
    ConservationLedger,
    ConservationMonitor,
    ConservationTotals,
)
from neurde.simulation.metrics import (
    MetricKinds,
    MetricsAccumulator,
    PendingSample,
    StepSample,
)
from neurde.simulation.protocols import StatisticsOwner
from neurde.simulation.rollout_control import RolloutControl
from neurde.simulation.rollout_entry import RolloutEntry
from neurde.simulation.solver_runtime import SolverRuntime
from neurde.simulation.statistics import SimulationStatistics
from neurde.solver import get_solver_class
from neurde.solver.base import KineticSolver
from neurde.solver.base.compile_layout import CompileLayout
from neurde.solver.base.learned import LearnedComponent
from neurde.solver.base.protocols import ComponentState
from neurde.solver.base.solver import BaseSolver, StepResult
from neurde.solver.finite_volume.populations.frames import FrameMap
from neurde.solver.finite_volume.populations.kinetics import EquilibriumLookup, Kinetics
from neurde.solver.finite_volume.populations.population_map import PopulationLatticeMap
from neurde.solver.finite_volume.reconstruction.profile import Profile, Step
from neurde.solver.finite_volume.reconstruction.schemes import (
    RECONSTRUCTIONS,
    Reconstruction,
    build_reconstruction,
    register_reconstruction,
)
from neurde.solver.finite_volume.transport.ghosts import DomainEdges
from neurde.solver.lbm.solver import LBMSolver
from neurde.solver.lbm.stream.fixed.standard import StandardStream
from neurde.solver.registry import SOLVER_REGISTRY, register_solver
from neurde.solver.surrogate.network import NetworkSurrogate
from neurde.solver.surrogate.registry import (
    SURROGATE_MODEL_REGISTRY,
    get_surrogate_model_class,
    register_surrogate_model,
)
from neurde.solver.surrogate.solver import SurrogateSolver
from neurde.utils.limiters import LIMITER_CLASSES, SlopeLimiter, register_limiter
from neurde.utils.ode import (
    TABLEAUX,
    ButcherTableau,
    register_tableau,
    resolve_tableau,
    rk_step,
)

__all__ = [
    "BaseSolver",
    "BlockCNNSurrogateModelConfig",
    "ButcherTableau",
    "CNOSurrogateModelConfig",
    "CellMapProducer",
    "CompileLayout",
    "ComponentState",
    "ConservationLedger",
    "ConservationMonitor",
    "ConservationTotals",
    "ConvolutionalSurrogateModelConfig",
    "DomainEdges",
    "DugksFacePCConfig",
    "DugksReconstructionConfig",
    "DugksTransportConfig",
    "EquilibriumLookup",
    "FNOSurrogateModelConfig",
    "FiniteVolumeSolverConfig",
    "FrameMap",
    "InputMap",
    "InterpolationKernelConfig",
    "KineticSolver",
    "KineticTransformerSurrogateModelConfig",
    "Kinetics",
    "LBMSolver",
    "LBMSolverConfig",
    "LIMITER_CLASSES",
    "LearnedComponent",
    "MetricKinds",
    "MetricsAccumulator",
    "ModelConfig",
    "NetworkSurrogate",
    "NetworkSurrogateModelConfig",
    "NodeFrame",
    "OutputScale",
    "PendingSample",
    "PopulationLatticeMap",
    "Profile",
    "RECONSTRUCTIONS",
    "Reconstruction",
    "Representation",
    "RolloutControl",
    "RolloutEntry",
    "SOLVER_CONFIGS",
    "SOLVER_REGISTRY",
    "SURROGATE_MODEL_CONFIGS",
    "SURROGATE_MODEL_REGISTRY",
    "SemiLagrangianTransportConfig",
    "SimulationStatistics",
    "SlopeLimiter",
    "SolverConfig",
    "SolverConfigBase",
    "SolverRuntime",
    "StageSchemeConfig",
    "StandardStream",
    "StatisticsOwner",
    "Step",
    "StepResult",
    "StepSample",
    "SurrogateModelConfig",
    "SurrogateModelConfigBase",
    "SurrogateSolver",
    "SurrogateSolverConfig",
    "TABLEAUX",
    "TransformerSurrogateModelConfig",
    "TransportConfig",
    "UNetSurrogateModelConfig",
    "VanillaTransformerSurrogateModelConfig",
    "build_reconstruction",
    "get_solver_class",
    "get_surrogate_model_class",
    "register_limiter",
    "register_reconstruction",
    "register_solver",
    "register_surrogate_model",
    "register_tableau",
    "resolve_tableau",
    "rk_step",
]

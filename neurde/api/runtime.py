# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Compose, launch, record and read a run, and the campaigns that run many.

The facade holds the Hydra compose entry, the process and decomposition config, the
rollout readers and writers, the curricula and the grid and sweep manifests.

``neurde.public`` lists the names. Each one imports from this module, and the module that
defines it is free to move.
"""

from __future__ import annotations

from neurde.campaigns.grid.manifest import (
    GridManifest,
    PlannedPoint,
    PointState,
    Predecessor,
)
from neurde.campaigns.grid.plan import MANIFEST_FILENAME
from neurde.checkpoints.site import CheckpointSite
from neurde.config.common.rollout_backends import (
    ROLLOUT_BACKEND_REGISTRY,
    RolloutBackendRegistration,
    register_rollout_backend,
)
from neurde.config.components.async_drain import AsyncDrainConfig
from neurde.config.components.conservation_monitor import (
    ConservationMonitorConfig,
)
from neurde.config.components.domain_decomposition import DomainDecompositionConfig
from neurde.config.components.io import IOConfig
from neurde.config.components.launch import (
    DistributedConfig,
    LaunchConfig,
    SlurmLaunchConfig,
    TrackerConfig,
)
from neurde.config.components.paths import PathsConfig
from neurde.config.components.runtime_control import (
    AlarmConfig,
    AlarmRegionConfig,
    BindingConfig,
    RuntimeControlConfig,
    SignalConfig,
    TrackConfig,
    TrackReference,
    WhenConfig,
)
from neurde.config.components.runtime_logging import RuntimeLoggingConfig
from neurde.config.components.training import (
    ComponentTrainConfig,
    CurriculumConfig,
    DatasetTrainConfig,
    FlopEstimateConfig,
    GradientClippingConfig,
    MixtureMember,
    OptimizerConfig,
    SchedulerConfig,
    TrainerTrainConfig,
    TrainingLoopConfig,
)
from neurde.config.task_models import (
    AnalyzePeriodicFlowTaskConfig,
    CoarseGrainTaskConfig,
    EvalTaskConfig,
    OptimizeGridTaskConfig,
    SimulateTaskConfig,
    TaskConfig,
    TrainComponentTaskConfig,
    TrainSolverTaskConfig,
    TrainSurrogateTaskConfig,
    VerifyTaskConfig,
    VisualizeTaskConfig,
)
from neurde.io.gather.recorder import ResultRecorder
from neurde.io.rollout.backends.protocol import (
    GroupedRolloutWriter,
    PairedForecastWriter,
)
from neurde.io.rollout.backends.recording import RecordingBackend
from neurde.io.rollout.read.grouped import GroupedRolloutReader, StoredArray
from neurde.logging import NeurdeProcessLog
from neurde.runtime.distributed.domain import build_domain_decomposition
from neurde.runtime.distributed.fft import (
    DistributedComplexFFT,
    global_mode_index,
    local_fftfreq_grid,
    partner_mode_index,
    redistribute_from_lbm_brick,
    redistribute_to_lbm_brick,
    require_mpi4py_fft,
)
from neurde.runtime.distributed.layout import AxisNeighbors, DomainDecomposition
from neurde.runtime.distributed.process import (
    ProcessConfig,
    ProcessConfigOverrides,
    make_process_config,
    single_process_config,
)
from neurde.runtime.hydra.compose import compose_run_config
from neurde.training.curriculum import (
    CURRICULUM_REGISTRY,
    Curriculum,
    CurriculumBuilder,
    CurriculumUpdate,
    register_curriculum,
)

__all__ = [
    "AlarmConfig",
    "AlarmRegionConfig",
    "AnalyzePeriodicFlowTaskConfig",
    "AsyncDrainConfig",
    "AxisNeighbors",
    "BindingConfig",
    "CURRICULUM_REGISTRY",
    "CheckpointSite",
    "CoarseGrainTaskConfig",
    "ComponentTrainConfig",
    "ConservationMonitorConfig",
    "Curriculum",
    "CurriculumBuilder",
    "CurriculumConfig",
    "CurriculumUpdate",
    "DatasetTrainConfig",
    "DistributedComplexFFT",
    "DistributedConfig",
    "DomainDecomposition",
    "DomainDecompositionConfig",
    "EvalTaskConfig",
    "FlopEstimateConfig",
    "GradientClippingConfig",
    "GridManifest",
    "GroupedRolloutReader",
    "GroupedRolloutWriter",
    "IOConfig",
    "LaunchConfig",
    "MANIFEST_FILENAME",
    "MixtureMember",
    "NeurdeProcessLog",
    "OptimizeGridTaskConfig",
    "OptimizerConfig",
    "PairedForecastWriter",
    "PathsConfig",
    "PlannedPoint",
    "PointState",
    "Predecessor",
    "ProcessConfig",
    "ProcessConfigOverrides",
    "ROLLOUT_BACKEND_REGISTRY",
    "RecordingBackend",
    "ResultRecorder",
    "RolloutBackendRegistration",
    "RuntimeControlConfig",
    "RuntimeLoggingConfig",
    "SchedulerConfig",
    "SignalConfig",
    "SimulateTaskConfig",
    "SlurmLaunchConfig",
    "StoredArray",
    "TaskConfig",
    "TrackConfig",
    "TrackReference",
    "TrackerConfig",
    "TrainComponentTaskConfig",
    "TrainSolverTaskConfig",
    "TrainSurrogateTaskConfig",
    "TrainerTrainConfig",
    "TrainingLoopConfig",
    "VerifyTaskConfig",
    "VisualizeTaskConfig",
    "WhenConfig",
    "build_domain_decomposition",
    "compose_run_config",
    "global_mode_index",
    "local_fftfreq_grid",
    "make_process_config",
    "partner_mode_index",
    "redistribute_from_lbm_brick",
    "redistribute_to_lbm_brick",
    "register_curriculum",
    "register_rollout_backend",
    "require_mpi4py_fft",
    "single_process_config",
]

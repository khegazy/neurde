# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The scores of a run, the evaluation config, and the diagnostics of a forecast.

A metric term scores a rollout against a reference. A plugin registers one with
``register_metric_term``.

``neurde.public`` lists the names. Each one imports from this module, and the module that
defines it is free to move.
"""

from __future__ import annotations

from neurde.config.components.evaluation import (
    ComponentEvalConfig,
    EvalDatasetBaseConfig,
    EvalDatasetSubsetConfig,
    EvaluateConfig,
    ForecastConfig,
    ForecastTimesConfig,
    TrainingEvalConfig,
)
from neurde.config.components.metric_terms import (
    METRIC_TERM_REGISTRY,
    EmptyParams,
    EvalEnvelope,
    EvalTerm,
    LossEnvelope,
    LossTerm,
    MetricParams,
    MetricTermRegistration,
    SupervisionSpec,
    metric_term_registration,
    parse_eval_map,
    parse_loss_map,
    register_metric_term,
)
from neurde.data.sample import PhysicsBuckets, SupervisedSample
from neurde.diagnostics.diagnostics import DIAGNOSTIC_NAMES
from neurde.diagnostics.periodic import run_periodic_flow_analysis, strain_rate_tensor
from neurde.diagnostics.periodic.forecast_metrics import ForecastScores, forecast_scores
from neurde.evaluation.metrics.terms import Metrics
from neurde.evaluation.norms import relative_l2_error
from neurde.verification.load import (
    VerifyArtifacts,
    VerifyCaseFn,
    VerifyCfg,
    load_verify,
    run_case_verify,
)
from neurde.verification.report import VerificationReport

__all__ = [
    "ComponentEvalConfig",
    "DIAGNOSTIC_NAMES",
    "EmptyParams",
    "EvalDatasetBaseConfig",
    "EvalDatasetSubsetConfig",
    "EvalEnvelope",
    "EvalTerm",
    "EvaluateConfig",
    "ForecastConfig",
    "ForecastScores",
    "ForecastTimesConfig",
    "LossEnvelope",
    "LossTerm",
    "METRIC_TERM_REGISTRY",
    "MetricParams",
    "MetricTermRegistration",
    "Metrics",
    "PhysicsBuckets",
    "SupervisedSample",
    "SupervisionSpec",
    "TrainingEvalConfig",
    "VerificationReport",
    "VerifyArtifacts",
    "VerifyCaseFn",
    "VerifyCfg",
    "forecast_scores",
    "load_verify",
    "metric_term_registration",
    "parse_eval_map",
    "parse_loss_map",
    "register_metric_term",
    "relative_l2_error",
    "run_case_verify",
    "run_periodic_flow_analysis",
    "strain_rate_tensor",
]

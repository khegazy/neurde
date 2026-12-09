# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The analytical FLOP formulas of Neurde, with one multiply-accumulate counted as 2 FLOPs.

The package has one module for each family: ``ops``, ``learned_closure``, ``stabilizer`` and
``physics``. It re-exports their formulas, and callers import from the package. The
training-time accounting (``TrainingFlopEstimator`` and the accumulators) lives in
``neurde.training.flops``.
"""

from __future__ import annotations

from neurde.simulation.flop_formulas.learned_closure import (
    ForwardFlopBreakdown,
    branch_flop_log_metrics,
    cnn_lambda_learned_closure_forward_flop_breakdown,
    learned_closure_cfg_with_resolved_vit_channels,
    learned_closure_forward_flops,
    mlp_learned_closure_forward_flop_breakdown,
    multihead_attention_flops,
    renormalization_forward_flops,
    resolve_vit_input_channels,
    vit_lambda_learned_closure_forward_flop_breakdown,
    vit_transformer_block_flops,
)
from neurde.simulation.flop_formulas.ops import (
    conv_net_flops,
    count_parameters,
    dense_net_flops,
    einsum_flops,
    linear_flops,
)
from neurde.simulation.flop_formulas.physics import (
    bgk_collision_flops,
    entropic_nr_iteration_flops,
    entropic_nr_setup_flops,
    maxent_analytic_guess_flops,
    maxent_feq_residual_flops,
    maxent_jacobian_solve_flops,
    maxent_newton_executed_flops,
    polynomial_equilibrium_flops,
    swe_polynomial_equilibrium_flops,
)
from neurde.simulation.flop_formulas.stabilizer import (
    entropy_alpha_site_flops,
    entropy_root_deq_encoder_flops,
    entropy_root_deq_update_flops,
    estimate_deq_forward_flops,
    estimate_entropy_root_deq_forward_flops,
    stabilizer_mlp_flops,
)

__all__ = [
    "ForwardFlopBreakdown",
    "bgk_collision_flops",
    "branch_flop_log_metrics",
    "cnn_lambda_learned_closure_forward_flop_breakdown",
    "conv_net_flops",
    "count_parameters",
    "dense_net_flops",
    "einsum_flops",
    "entropy_alpha_site_flops",
    "entropy_root_deq_encoder_flops",
    "entropy_root_deq_update_flops",
    "entropic_nr_iteration_flops",
    "entropic_nr_setup_flops",
    "estimate_deq_forward_flops",
    "estimate_entropy_root_deq_forward_flops",
    "linear_flops",
    "maxent_analytic_guess_flops",
    "maxent_feq_residual_flops",
    "maxent_jacobian_solve_flops",
    "maxent_newton_executed_flops",
    "mlp_learned_closure_forward_flop_breakdown",
    "multihead_attention_flops",
    "learned_closure_cfg_with_resolved_vit_channels",
    "learned_closure_forward_flops",
    "polynomial_equilibrium_flops",
    "renormalization_forward_flops",
    "resolve_vit_input_channels",
    "stabilizer_mlp_flops",
    "swe_polynomial_equilibrium_flops",
    "vit_lambda_learned_closure_forward_flop_breakdown",
    "vit_transformer_block_flops",
]

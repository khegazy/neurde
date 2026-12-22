# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""Analytical FLOP estimates for learned closures: `neurde/simulation/flop_formulas/learned_closure.py`."""

from __future__ import annotations

from neurde.config.components.learned_closure import (
    LearnedClosure,
    MLPMethodConfig,
    RenormalizationConfig,
    ViTLambdaMethodConfig,
)
from neurde.simulation.flop_formulas import (
    dense_net_flops,
    learned_closure_forward_flops,
    mlp_learned_closure_forward_flop_breakdown,
    multihead_attention_flops,
    renormalization_forward_flops,
    resolve_vit_input_channels,
    vit_lambda_learned_closure_forward_flop_breakdown,
    vit_transformer_block_flops,
)
from tests.support.assertions import narrow
from tests.support.configs import learned_closure_config


def test_mlp_forward_flops_match_the_hand_count() -> None:
    cfg = MLPMethodConfig(
        activation="relu", coeff_layers=[4, 16, 8], basis_layers=[2, 16, 8]
    )
    n, q, p = 1000, 9, 8

    expected = (
        dense_net_flops(cfg.coeff_layers, n)
        + dense_net_flops(cfg.basis_layers, q)
        + 2 * n * p * q
        + n * q
    )

    assert (
        mlp_learned_closure_forward_flop_breakdown(cfg, n, q).total_forward == expected
    )


def test_learned_equilibrium_flops_are_the_method_plus_its_renormalization() -> None:
    cfg = learned_closure_config(
        {
            "type": "learned_equilibrium",
            "renormalization": {"form": "exponential"},
            "method": {
                "type": "mlp",
                "activation": "relu",
                "coeff_layers": [4, 16, 8],
                "basis_layers": [2, 16, 8],
            },
        },
        kind=LearnedClosure,
    )

    flops, suffix, extras = learned_closure_forward_flops(
        cfg, n_spatial_points=1000, spatial_shape=(10, 10), batch_size=10, lattice_q=9
    )

    method_flops = mlp_learned_closure_forward_flop_breakdown(
        narrow(cfg.method, MLPMethodConfig), 1000, 9, count_exp=False
    ).total_forward
    renorm_flops = renormalization_forward_flops(
        RenormalizationConfig(form="exponential"), n_spatial_points=1000, lattice_q=9
    )
    assert suffix == "learned_equilibrium_mlp"
    assert flops == method_flops + renorm_flops
    assert extras["renormalization_exponential"] == renorm_flops
    assert extras["coeff"] + extras["basis"] + extras["contraction"] == method_flops
    assert "exp" not in extras
    assert extras["coeff"] > extras["basis"]  # N=1000 >> Q=9


def test_a_closure_that_is_not_learned_has_no_analytical_estimate() -> None:
    cfg = learned_closure_config({"type": "extended"})

    estimate = learned_closure_forward_flops(
        cfg, n_spatial_points=1000, spatial_shape=(10, 10), batch_size=10, lattice_q=9
    )

    assert estimate == (0, None, {})


def test_vit_forward_flops_split_into_the_embed_transformer_and_head() -> None:
    cfg = ViTLambdaMethodConfig(
        activation="gelu",
        basis_layers=[2, 8, 4],
        patch_size=4,
        embed_dim=16,
        depth=2,
        num_heads=2,
        mlp_dim=32,
        in_channels=4,
        pad_to_patch_multiple=True,
    )

    # 7x7 pads to 8x8 -> 2x2 patches
    breakdown = vit_lambda_learned_closure_forward_flop_breakdown(
        cfg,
        spatial_shape=(7, 7),
        n_batch=2,
        lattice_q=9,
        in_channels=4,
        count_exp=False,
    )

    b, n_patches, e, depth, mlp, p = 2, 4, 16, 2, 32, 4
    tokens_per_patch = 16
    patch_embed = 2 * b * 4 * e * tokens_per_patch * n_patches
    pos = b * n_patches * e
    transformer = depth * vit_transformer_block_flops(
        batch_size=b, seq_len=n_patches, embed_dim=e, mlp_dim=mlp
    )
    head = 2 * b * n_patches * e * (p * tokens_per_patch)
    assert breakdown.coeff_forward == patch_embed + pos + transformer + head
    assert breakdown.basis_forward == dense_net_flops(cfg.basis_layers, 9)
    # Contraction runs over the original (unpadded) sites: 2 * 7 * 7
    assert breakdown.contraction_forward == 2 * (2 * 49) * p * 9
    assert breakdown.exp_forward == 0
    assert multihead_attention_flops(batch_size=2, seq_len=4, embed_dim=16) == (
        8 * 2 * 4 * 16 * 16 + 4 * 2 * 4 * 4 * 16
    )


def test_vit_channels_are_resolved_from_the_closures_inputs() -> None:
    cfg = learned_closure_config(
        {
            "type": "learned_equilibrium",
            "renormalization": {"form": "identity"},
            "input_observables": ["density", "velocity"],
            "method": {
                "type": "vit_lambda",
                "activation": "gelu",
                "basis_layers": [2, 8, 4],
                "patch_size": 4,
                "embed_dim": 16,
                "depth": 2,
                "num_heads": 2,
                "mlp_dim": 32,
                "pad_to_patch_multiple": True,
            },
        },
        kind=LearnedClosure,
    )

    # density (1) + velocity (D=2) -> 3 input channels
    flops, suffix, extras = learned_closure_forward_flops(
        cfg,
        n_spatial_points=2 * 7 * 7,
        spatial_shape=(7, 7),
        batch_size=2,
        lattice_q=9,
        spatial_dim=2,
    )

    assert suffix == "learned_equilibrium_vit_lambda"
    assert flops == extras["coeff"] + extras["basis"] + extras["contraction"]
    assert extras["coeff"] > 0
    assert extras["basis"] > 0


def test_vit_channels_count_a_calculated_distribution_the_closure_takes_as_input() -> (
    None
):
    """The refs in ``input_dists`` (``{type: neq}``) are expanded to the labels the live
    model featurizes, not read as strings."""
    cfg = learned_closure_config(
        {
            "type": "learned_equilibrium",
            "renormalization": {"form": "identity"},
            "input_dists": ["F", {"type": "neq"}],
            "input_observables": ["density"],
            "method": {
                "type": "vit_lambda",
                "activation": "gelu",
                "basis_layers": [2, 8, 4],
                "patch_size": 4,
                "embed_dim": 16,
                "depth": 2,
                "num_heads": 2,
                "mlp_dim": 32,
                "pad_to_patch_multiple": True,
            },
        },
        kind=LearnedClosure,
    )

    channels = resolve_vit_input_channels(
        narrow(cfg.method, ViTLambdaMethodConfig),
        learned_closure_cfg=cfg,
        lattice_q=9,
        spatial_dim=2,
    )

    # F (Q) + its non-equilibrium part (Q) + density (1)
    assert channels == 9 + 9 + 1


def test_a_correction_costs_a_projection_per_constraint() -> None:
    n, q, d = 1000, 9, 2

    flops = renormalization_forward_flops(
        RenormalizationConfig(form="exponential", correct=(0, 1, 2)),
        n_spatial_points=n,
        lattice_q=q,
        spatial_dim=d,
    )

    assert flops == n * q + 4 * (1 + 2 + 3) * n * q

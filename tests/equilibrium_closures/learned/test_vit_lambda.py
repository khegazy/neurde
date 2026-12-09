# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""The ViT-lambda closure (`...equilibriums.learned_closure.vit_lambda`): eager patch
embedding."""

from __future__ import annotations

import torch
from tests.support.contexts import CPU64


def test_vit_lambda_patch_embed_uses_eager_conv() -> None:
    from neurde.config.components.learned_closure import ViTLambdaMethodConfig
    from neurde.equilibrium_closures.learned.vit_lambda import (
        PatchEmbedNd,
        ViTLambdaMethod,
    )

    device = torch.device("cpu")
    patch = PatchEmbedNd(2, 4, 16, patch_size=4, dtype=torch.float64, device=device)
    assert isinstance(patch.proj, torch.nn.Conv2d)
    assert patch.proj.in_channels == 4

    model = ViTLambdaMethod(
        model_config=ViTLambdaMethodConfig(
            activation="gelu",
            basis_layers=[2, 8, 4],
            patch_size=4,
            embed_dim=16,
            depth=1,
            num_heads=2,
            mlp_dim=32,
        ),
        n_dims=2,
        numeric=CPU64,
        input_feature_channels=4,
    )
    assert model.patch_embed.proj.in_channels == 4
    assert all(param.numel() > 0 for param in model.parameters())

    x = torch.randn(1, 4, 8, 8, dtype=torch.float64)
    lattice = torch.randn(9, 2, dtype=torch.float64)
    out = model(x, lattice, 2)
    assert out.shape[0] == 1


def test_a_vit_method_armed_in_a_dtype_builds_its_lazy_parts_in_it() -> None:
    from neurde.config.components.learned_closure import ViTLambdaMethodConfig
    from neurde.equilibrium_closures.learned.vit_lambda import ViTLambdaMethod

    model = ViTLambdaMethod(
        model_config=ViTLambdaMethodConfig(
            activation="gelu",
            basis_layers=[2, 8, 4],
            patch_size=4,
            embed_dim=16,
            depth=1,
            num_heads=2,
            mlp_dim=32,
        ),
        n_dims=2,
        numeric=CPU64,
        input_feature_channels=4,
    )

    model.arm(torch.float32)

    assert model.dtype == torch.float32
    assert {p.dtype for p in model.parameters()} == {torch.float32}

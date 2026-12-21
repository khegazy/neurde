# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The analytical forward-pass FLOP formulas of the learned closure architectures.

The formulas cover the MLP, CNN-λ and ViT-λ methods and the renormalization, with the
FLOPs of each branch. The package re-exports the file, and callers such as
``learned.equilibrium`` and ``training.flops`` use the package. It is one module for the
learned closure family. The formulas read the learned closure configs, so they stay apart from
``physics``, which needs no model config.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import torch.nn as nn

from neurde.config.components.closure_base import ClosureConfig
from neurde.config.components.learned_closure import (
    CNNLambdaMethodConfig,
    LearnedClosure,
    MLPMethodConfig,
    ViTLambdaMethodConfig,
)
from neurde.simulation.flop_formulas.ops import (
    conv_net_flops,
    dense_net_flops,
    einsum_flops,
)
from neurde.utils.ml.layers import normalize_patch_size


@dataclass(frozen=True)
class ForwardFlopBreakdown:
    """
    The FLOP split of one forward pass of a λ/φ learned closure method.

    Args:
        coeff_forward: The FLOPs of the coefficient (λ) branch.
        basis_forward: The FLOPs of the basis (φ) branch.
        contraction_forward: The FLOPs of the contraction of the coefficients with the
            basis.
        exp_forward: The FLOPs of the exponentiation. Zero when the caller does not
            count it.
    """

    coeff_forward: int
    basis_forward: int
    contraction_forward: int
    exp_forward: int

    @property
    def total_forward(self) -> int:
        """The FLOPs of the four parts together."""
        return (
            self.coeff_forward
            + self.basis_forward
            + self.contraction_forward
            + self.exp_forward
        )

    @property
    def coeff_fraction(self) -> float:
        """The share of the total in the coefficient branch, 0 for an empty total."""
        total = self.total_forward
        if total <= 0:
            return 0.0
        return self.coeff_forward / total

    @property
    def basis_fraction(self) -> float:
        """The share of the total in the basis branch, 0 for an empty total."""
        total = self.total_forward
        if total <= 0:
            return 0.0
        return self.basis_forward / total

    def as_component_dict(self) -> dict[str, int]:
        """
        Return the parts as a dict of ints.

        The keys suit ``FlopBreakdown.components`` and the tracker extras.

        Returns:
            The FLOPs under ``coeff``, ``basis`` and ``contraction``, and under ``exp``
            when it is not zero.
        """
        out = {
            "coeff": self.coeff_forward,
            "basis": self.basis_forward,
            "contraction": self.contraction_forward,
        }
        if self.exp_forward:
            out["exp"] = self.exp_forward
        return out


_BRANCH_SUFFIXES = ("coeff", "basis", "contraction", "exp")


def branch_flop_log_metrics(
    components: Mapping[str, int],
    *,
    prefix: str = "flops",
    cumulative: bool = False,
) -> dict[str, float]:
    """
    Return the absolute and fractional λ/φ branch FLOPs from component maps.

    The function matches keys that end in ``_coeff``, ``_basis``, ``_contraction`` or
    ``_exp`` (the trainer). It also matches the bare names (the planner extras).

    Args:
        components: The FLOPs of each component, by key.
        prefix: The first part of each metric key.
        cumulative: Whether the metrics are cumulative. They then use
            ``cumulative_branch`` in place of ``branch``.

    Returns:
        The FLOPs of each branch and the coefficient and basis fractions, under
        ``<prefix>/<branch>/<name>``. The dict is empty when no branch has FLOPs.
    """
    totals = {suffix: 0 for suffix in _BRANCH_SUFFIXES}
    for key, value in components.items():
        for suffix in _BRANCH_SUFFIXES:
            if key == suffix or key.endswith(f"_{suffix}"):
                totals[suffix] += value
                break
    method_total = sum(totals.values())
    if method_total <= 0:
        return {}

    mid = "cumulative_branch" if cumulative else "branch"
    metrics = {
        f"{prefix}/{mid}/coeff": float(totals["coeff"]),
        f"{prefix}/{mid}/basis": float(totals["basis"]),
        f"{prefix}/{mid}/contraction": float(totals["contraction"]),
        f"{prefix}/{mid}/coeff_fraction": totals["coeff"] / method_total,
        f"{prefix}/{mid}/basis_fraction": totals["basis"] / method_total,
    }
    if totals["exp"]:
        metrics[f"{prefix}/{mid}/exp"] = float(totals["exp"])
    return metrics


def mlp_learned_closure_forward_flop_breakdown(
    model_config: MLPMethodConfig,
    n_spatial_points: int,
    lattice_q: int,
    *,
    count_exp: bool = True,
) -> ForwardFlopBreakdown:
    """
    Return the forward FLOP split of the learned MLP learned closure, per batch.

    Args:
        model_config: The MLP method config.
        n_spatial_points: The number of spatial sites in the batch.
        lattice_q: The number of lattice velocities.
        count_exp: Whether to count the exponentiation.

    Returns:
        The FLOP split.
    """
    coeff_layers = model_config.coeff_layers
    basis_layers = model_config.basis_layers
    n = n_spatial_points
    q = lattice_q
    p = coeff_layers[-1]
    return ForwardFlopBreakdown(
        coeff_forward=dense_net_flops(coeff_layers, n),
        basis_forward=dense_net_flops(basis_layers, q),
        contraction_forward=einsum_flops("bi,ni->bn", (n, p), (q, p)),
        exp_forward=n * q if count_exp else 0,
    )


def cnn_lambda_learned_closure_forward_flop_breakdown(
    model_config: CNNLambdaMethodConfig,
    spatial_shape: Sequence[int],
    n_batch: int,
    lattice_q: int,
    *,
    count_exp: bool = True,
) -> ForwardFlopBreakdown:
    """
    Return the forward FLOP split of the CNN-λ learned closure, per batch.

    Args:
        model_config: The CNN-λ method config.
        spatial_shape: The size of each spatial axis of one sample.
        n_batch: The number of samples.
        lattice_q: The number of lattice velocities.
        count_exp: Whether to count the exponentiation.

    Returns:
        The FLOP split.
    """
    spatial = list(spatial_shape)
    n_spatial_points = n_batch * math.prod(spatial)
    p = model_config.coeff_conv_layers[-1]
    return ForwardFlopBreakdown(
        coeff_forward=conv_net_flops(
            model_config.coeff_conv_layers,
            model_config.coeff_kernels,
            spatial,
            n_batch=n_batch,
        ),
        basis_forward=dense_net_flops(model_config.basis_layers, lattice_q),
        contraction_forward=einsum_flops(
            "bi,ni->bn", (n_spatial_points, p), (lattice_q, p)
        ),
        exp_forward=n_spatial_points * lattice_q if count_exp else 0,
    )


def _vit_padded_spatial(
    spatial_shape: Sequence[int],
    patch_size: tuple[int, ...],
    *,
    pad_to_patch_multiple: bool,
) -> tuple[int, ...]:
    spatial = tuple(spatial_shape)
    if not pad_to_patch_multiple:
        for axis, (s, ps) in enumerate(zip(spatial, patch_size, strict=True)):
            if s % ps != 0:
                raise ValueError(
                    f"vit_lambda spatial dim {axis} (size={s}) must be divisible by "
                    f"patch_size[{axis}]={ps} when pad_to_patch_multiple is false."
                )
        return spatial
    return tuple(
        s + ((-s % ps) % ps) for s, ps in zip(spatial, patch_size, strict=True)
    )


def multihead_attention_flops(*, batch_size: int, seq_len: int, embed_dim: int) -> int:
    """
    Count the FLOPs of one ``nn.MultiheadAttention`` forward.

    The count is for batch-first self-attention. It covers the Q, K and V projections,
    the output projection and the two ``N×N`` matmuls. It ignores the softmax.

    Args:
        batch_size: The number of samples.
        seq_len: The sequence length ``N``.
        embed_dim: The embedding width.

    Returns:
        The FLOPs.
    """
    b, n, e = batch_size, seq_len, embed_dim
    return 8 * b * n * e * e + 4 * b * n * n * e


def vit_transformer_block_flops(
    *, batch_size: int, seq_len: int, embed_dim: int, mlp_dim: int
) -> int:
    """
    Count the FLOPs of one norm-free transformer block: attention and a two-layer FFN.

    Args:
        batch_size: The number of samples.
        seq_len: The sequence length.
        embed_dim: The embedding width.
        mlp_dim: The hidden width of the FFN.

    Returns:
        The FLOPs.
    """
    b, n, e, m = batch_size, seq_len, embed_dim, mlp_dim
    attn = multihead_attention_flops(batch_size=b, seq_len=n, embed_dim=e)
    ffn = 4 * b * n * e * m
    return attn + ffn


def resolve_vit_input_channels(
    method_config: ViTLambdaMethodConfig,
    *,
    learned_closure_cfg: LearnedClosure | None = None,
    lattice_q: int = 9,
    spatial_dim: int = 2,
) -> int:
    """
    Resolve the patch-embed input channels for the analytical vit_lambda FLOPs.

    Args:
        method_config: The ViT-λ method config. An ``in_channels`` other than -1 is the
            answer.
        learned_closure_cfg: The learned closure config, whose inputs give the channels when
            ``in_channels`` is -1.
        lattice_q: The number of lattice velocities.
        spatial_dim: The number of spatial dimensions.

    Returns:
        The number of input channels.

    Raises:
        ValueError: If the inputs of ``learned_closure_cfg`` are ``all``, or if neither the
            method config nor the learned closure config gives the channels.
    """
    if method_config.in_channels != -1:
        return method_config.in_channels
    if learned_closure_cfg is not None:
        dists = learned_closure_cfg.input_dists or []
        obs = learned_closure_cfg.input_observables or []
        if dists == "all" or obs == "all":
            raise ValueError(
                "vit_lambda analytical FLOPs cannot resolve in_channels from "
                "input_observables/input_dists='all'; set method.in_channels."
            )
        if dists or obs:
            from neurde.calculators import ChannelDims
            from neurde.solver.base.input_spec import (
                resolve_input_spec,
            )

            return resolve_input_spec(learned_closure_cfg).feature_channels(
                ChannelDims(D=spatial_dim, Q=lattice_q)
            )
    raise ValueError(
        "vit_lambda analytical FLOPs require method.in_channels or "
        "learned_closure input_dists/input_observables."
    )


def vit_lambda_learned_closure_forward_flop_breakdown(
    model_config: ViTLambdaMethodConfig,
    spatial_shape: Sequence[int],
    n_batch: int,
    lattice_q: int,
    *,
    in_channels: int,
    count_exp: bool = True,
) -> ForwardFlopBreakdown:
    """
    Return the forward FLOP split of the ViT-λ learned closure, per batch.

    The ``coeff_forward`` part covers the patch embed, the transformer stack and the
    coefficient head. The φ, contraction and exp parts match the MLP and CNN-λ helpers.

    Args:
        model_config: The ViT-λ method config.
        spatial_shape: The size of each spatial axis of one sample.
        n_batch: The number of samples.
        lattice_q: The number of lattice velocities.
        in_channels: The input channels of the patch embed.
        count_exp: Whether to count the exponentiation.

    Returns:
        The FLOP split.
    """
    spatial = list(spatial_shape)
    n_dims = len(spatial)
    patch_size = normalize_patch_size(model_config.patch_size, n_dims)
    pad = model_config.pad_to_patch_multiple
    padded = _vit_padded_spatial(spatial, patch_size, pad_to_patch_multiple=pad)
    patch_grid = tuple(s // ps for s, ps in zip(padded, patch_size, strict=True))
    num_patches = math.prod(patch_grid)
    tokens_per_patch = math.prod(patch_size)

    b = n_batch
    e = model_config.embed_dim
    depth = model_config.depth
    mlp_dim = model_config.mlp_dim
    p = model_config.basis_layers[-1]
    c_in = in_channels

    # Patch embed: strided conv, kernel=stride=patch_size.
    patch_embed = 2 * b * c_in * e * tokens_per_patch * num_patches
    # Positional add (elementwise).
    pos_add = b * num_patches * e
    transformer = depth * vit_transformer_block_flops(
        batch_size=b, seq_len=num_patches, embed_dim=e, mlp_dim=mlp_dim
    )
    coeff_head = 2 * b * num_patches * e * (p * tokens_per_patch)
    coeff = patch_embed + pos_add + transformer + coeff_head

    n_sites = b * math.prod(spatial)
    return ForwardFlopBreakdown(
        coeff_forward=coeff,
        basis_forward=dense_net_flops(model_config.basis_layers, lattice_q),
        contraction_forward=einsum_flops("bi,ni->bn", (n_sites, p), (lattice_q, p)),
        exp_forward=n_sites * lattice_q if count_exp else 0,
    )


def renormalization_forward_flops(
    name: str,
    *,
    n_spatial_points: int,
    lattice_q: int,
    spatial_dim: int = 2,
) -> int:
    """
    Count the forward FLOPs of ``EquilibriumRenormalization`` on one batch.

    The count covers the elementwise operations at ``n_spatial_points`` sites with
    ``lattice_q`` directions. The einsum-heavy steps use the same MAC = 2 convention as
    the rest of the package.

    Args:
        name: The renormalization name. ``identity`` and the empty name cost nothing.
        n_spatial_points: The number of spatial sites in the batch.
        lattice_q: The number of lattice velocities.
        spatial_dim: The number of spatial dimensions.

    Returns:
        The FLOPs.

    Raises:
        ValueError: If the renormalization has no analytical FLOP estimate.
    """
    n = n_spatial_points
    q = lattice_q
    d = spatial_dim
    if name in ("identity", "", None):
        return 0
    if name == "exponential":
        return n * q
    if name == "weighted_exponential":
        return 3 * n * q
    if name == "density_exponential":
        return 2 * n * q
    if name == "density_weighted_exponential":
        return 4 * n * q
    if name == "energy_softmax":
        return 8 * n * q + 4 * n * d
    if name == "energy_softmax_flux_correction":
        m = 1 + d
        return 8 * n * q + 4 * n * d + 2 * n * q + 4 * m * n * q + 4 * n * d
    if name == "softmax_mass":
        return 6 * n * q
    if name == "linear_mass_correction":
        return 5 * n * q
    if name == "conservative_projection":
        m = 1 + d
        return 2 * n * q + 4 * m * n * q
    if name == "softmax_momentum_correction":
        return 6 * n * q + 4 * n * q * d
    raise ValueError(
        f"Unsupported equilibrium renormalization {name!r} for analytical FLOP estimates."
    )


def learned_closure_forward_flops(
    learned_closure_cfg: ClosureConfig,
    *,
    n_spatial_points: int,
    spatial_shape: Sequence[int],
    batch_size: int,
    lattice_q: int,
    spatial_dim: int = 2,
) -> tuple[int, str | None, dict[str, int]]:
    """
    Return the forward FLOPs of a learned closure.

    The result also holds the component suffix and the extra components. Only a learned
    equilibrium with an MLP, CNN-λ or ViT-λ method has an analytical estimate. Any other
    closure gives ``(0, None, {})``. The extra components hold the method branches and
    the renormalization, keyed for logging.

    Args:
        learned_closure_cfg: The closure config.
        n_spatial_points: The number of spatial sites in the batch.
        spatial_shape: The size of each spatial axis of one sample.
        batch_size: The number of samples.
        lattice_q: The number of lattice velocities.
        spatial_dim: The number of spatial dimensions.

    Returns:
        The total forward FLOPs, the component suffix (``None`` without an estimate) and
        the extra components by key.
    """
    if not isinstance(learned_closure_cfg, LearnedClosure):
        return 0, None, {}
    layers = learned_closure_cfg.method
    extra: dict[str, int] = {}
    # The learned closure exponentiates in its renormalization, not in the method.
    if isinstance(layers, MLPMethodConfig):
        breakdown = mlp_learned_closure_forward_flop_breakdown(
            layers, n_spatial_points, lattice_q, count_exp=False
        )
    elif isinstance(layers, CNNLambdaMethodConfig):
        breakdown = cnn_lambda_learned_closure_forward_flop_breakdown(
            layers, spatial_shape, batch_size, lattice_q, count_exp=False
        )
    elif isinstance(layers, ViTLambdaMethodConfig):
        breakdown = vit_lambda_learned_closure_forward_flop_breakdown(
            layers,
            spatial_shape,
            batch_size,
            lattice_q,
            in_channels=resolve_vit_input_channels(
                layers,
                learned_closure_cfg=learned_closure_cfg,
                lattice_q=lattice_q,
                spatial_dim=spatial_dim,
            ),
            count_exp=False,
        )
    else:
        return 0, None, {}
    flops = breakdown.total_forward
    extra.update(breakdown.as_component_dict())
    suffix = f"learned_equilibrium_{learned_closure_cfg.method.type}"

    r_flops = renormalization_forward_flops(
        learned_closure_cfg.renormalization,
        n_spatial_points=n_spatial_points,
        lattice_q=lattice_q,
        spatial_dim=spatial_dim,
    )
    if r_flops:
        extra[f"renormalization_{learned_closure_cfg.renormalization}"] = r_flops
        flops += r_flops
    return flops, suffix, extra


def learned_closure_cfg_with_resolved_vit_channels(
    learned_closure_cfg: ClosureConfig, learned_closure_module: nn.Module
) -> ClosureConfig:
    """
    Copy a closure config with ``method.in_channels`` taken from a live ViT.

    Args:
        learned_closure_cfg: The closure config.
        learned_closure_module: The live learned closure module, whose ``method.patch_embed`` gives the
            channels.

    Returns:
        The copy. The config itself when it is not a learned ViT-λ equilibrium or the
        module has no patch embed.
    """
    if not isinstance(learned_closure_cfg, LearnedClosure):
        return learned_closure_cfg
    if not isinstance(learned_closure_cfg.method, ViTLambdaMethodConfig):
        return learned_closure_cfg
    patch_embed = getattr(
        getattr(learned_closure_module, "method", None), "patch_embed", None
    )
    in_channels = getattr(patch_embed, "in_channels", None)
    if in_channels is None:
        return learned_closure_cfg
    return learned_closure_cfg.model_copy(
        update={
            "method": learned_closure_cfg.method.model_copy(
                update={"in_channels": int(in_channels)}
            )
        }
    )

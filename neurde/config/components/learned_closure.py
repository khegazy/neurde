# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Define the learned closure config: the closure and its method configs.

``LearnedClosure`` is the config of the learned closure of a population. Its
``method`` block is chosen by ``type`` among :data:`METHOD_CONFIGS`, which the built-in
methods fill and a plugin adds to. The file is separate from closure.py for two reasons.
The method modules in :mod:`neurde.equilibrium_closures.learned` import their method
config from here. closure.py imports this file for the union.
"""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import (
    BaseModel,
    BeforeValidator,
    ConfigDict,
    NonNegativeInt,
    SerializeAsAny,
    field_validator,
)

from neurde.config.variants import Variants

from .closure_base import CLOSURE_CONFIGS, ClosureConfig, ClosureConfigBase


class MethodConfigBase(BaseModel):
    """The field that every method config has: the tag that names the method."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    type: str
    """Which method: the tag of the ``EquilibriumMethod`` that reads the block."""


METHOD_CONFIGS = Variants("equilibrium method", MethodConfigBase)
"""The models of ``method`` of a learned equilibrium by ``type``: a method adds its
own."""


@METHOD_CONFIGS.register
class MLPMethodConfig(MethodConfigBase):
    """The config of the MLP ``EquilibriumMethod``."""

    # The tag that selects this config in `METHOD_CONFIGS`.
    type: Literal["mlp"] = "mlp"
    # The activation between layers: `tanh`, `relu`, `gelu` or `selu`, in any case. The
    # last layer of each network has none.
    activation: str
    # The widths of the coefficient network, input width first and output width last. A
    # `-1` takes the number of input feature channels. The last width equals the last of
    # `basis_layers`.
    coeff_layers: list[int]
    # The widths of the basis network, which maps the lattice velocities. The input
    # width is first and the output width is last. A `-1` takes the number of spatial
    # dimensions. The output width is the number of coefficients.
    basis_layers: list[int]
    # What the network reads of its input features. `none` reads them as they are.
    # `compressible_dimensionless` takes the first channels to be the density, the velocity
    # and the temperature, and reads `log(density)`, `velocity / sqrt(temperature)` and
    # `log(temperature)`. The other channels pass through.
    input_transform: Literal["none", "compressible_dimensionless"] = "none"


@METHOD_CONFIGS.register
class CNNLambdaMethodConfig(MethodConfigBase):
    """The config of the CNN lambda ``EquilibriumMethod``."""

    # The tag that selects this config in `METHOD_CONFIGS`.
    type: Literal["cnn_lambda"] = "cnn_lambda"
    # The activation between layers: `tanh`, `relu`, `gelu` or `selu`, in any case. The
    # last layer of each network has none.
    activation: str
    # The channel counts of the coefficient convolutions, input channels first and
    # output channels last. A `-1` takes the number of input feature channels.
    coeff_conv_layers: list[int]
    # The kernel size of the convolutions, in cells. One integer applies to every layer.
    # A list gives one size for each layer.
    coeff_kernels: int | list[int]
    # The widths of the basis network, which maps the lattice velocities. The input
    # width is first and the output width is last. A `-1` takes the number of spatial
    # dimensions. The output width is the number of coefficients.
    basis_layers: list[int]


@METHOD_CONFIGS.register
class ViTLambdaMethodConfig(MethodConfigBase):
    """The config of the ViT lambda ``EquilibriumMethod``."""

    # The tag that selects this config in `METHOD_CONFIGS`.
    type: Literal["vit_lambda"] = "vit_lambda"
    # The activation between the layers of the basis network: `tanh`, `relu`, `gelu` or
    # `selu`, in any case. The last layer has none.
    activation: str
    # The widths of the basis network, which maps the lattice velocities. The input
    # width is first and the output width is last. A `-1` takes the number of spatial
    # dimensions. The output width is the number of coefficients.
    basis_layers: list[int]
    # The patch extent, in cells. One integer applies to every spatial axis. A list
    # gives one size for each axis.
    patch_size: int | list[int]
    # The width of the token of a patch.
    embed_dim: int
    # The number of transformer blocks.
    depth: int
    # The number of attention heads in each block.
    num_heads: int
    # The hidden width of the feed-forward network in each block.
    mlp_dim: int
    # The dropout probability in the attention and the feed-forward network of each
    # block.
    dropout: float = 0.1
    # Zero-pad the trailing edge of each spatial axis to a multiple of `patch_size` and
    # crop the coefficients back. When false, a size that `patch_size` does not divide
    # raises.
    pad_to_patch_multiple: bool = True
    # The number of input feature channels of the patch embedding. A count that the
    # closure passes wins over it. `-1` leaves the count to the closure, and the method
    # raises if the closure passes none.
    in_channels: int = -1


@METHOD_CONFIGS.register
class MhdGPercompCoeffMethodConfig(MethodConfigBase):
    """The config of ``MhdGPercompCoeffMethod``."""

    # The tag that selects this config in `METHOD_CONFIGS`.
    type: Literal["mhd_g_percomp_coeff"] = "mhd_g_percomp_coeff"
    # The activation between layers: `tanh`, `relu`, `gelu` or `selu`, in any case. The
    # last layer of each network has none.
    activation: str
    # The widths of the coefficient network of each of the two components, input width
    # first and output width last. A `-1` takes the number of input feature channels.
    # The last width equals the last of `basis_layers`.
    coeff_layers: list[int]
    # The widths of the basis network, which maps the lattice velocities. The input
    # width is first and the output width is last. A `-1` takes the number of spatial
    # dimensions. The output width is the number of coefficients, shared by the two
    # components.
    basis_layers: list[int]


@METHOD_CONFIGS.register
class MhdGSharedCoeffVecHeadMethodConfig(MethodConfigBase):
    """The config of ``MhdGSharedCoeffVecHeadMethod``."""

    # The tag that selects this config in `METHOD_CONFIGS`.
    type: Literal["mhd_g_shared_coeff_vec_head"] = "mhd_g_shared_coeff_vec_head"
    # The activation between layers: `tanh`, `relu`, `gelu` or `selu`, in any case. The
    # last layer of each network has none.
    activation: str
    # The widths of the coefficient network, input width first and output width last. A
    # `-1` takes the number of input feature channels. The last width is the number of
    # shared coefficients and equals the last of `basis_layers`.
    coeff_layers: list[int]
    # The widths of the basis network, which maps the lattice velocities. The input
    # width is first and the output width is last. A `-1` takes the number of spatial
    # dimensions. The output width equals the last of `coeff_layers`.
    basis_layers: list[int]


@METHOD_CONFIGS.register
class MhdGTraceless2x2MethodConfig(MethodConfigBase):
    """The config of ``MhdGTraceless2x2Method``."""

    # The tag that selects this config in `METHOD_CONFIGS`.
    type: Literal["mhd_g_traceless2x2"] = "mhd_g_traceless2x2"
    # The activation between layers: `tanh`, `relu`, `gelu` or `selu`, in any case. The
    # last layer of each network has none.
    activation: str
    # The widths of the coefficient network, input width first and output width last. A
    # `-1` takes the number of input feature channels. The last width equals the last of
    # `basis_layers`.
    coeff_layers: list[int]
    # The widths of the basis network, which maps the lattice velocities. The input
    # width is first and the output width is last. A `-1` takes the number of spatial
    # dimensions. The output width equals the last of `coeff_layers`.
    basis_layers: list[int]
    # The widths of the head network, which maps the features of a cell to the entries
    # of the 2 x 2 matrix. The input width is first. The last width is 3 for `traceless`
    # and 1 for `antisymmetric`.
    head_layers: list[int]
    # The form of the 2 x 2 matrix. `traceless` is `[[a, b], [c, -a]]` and
    # `antisymmetric` is `[[0, -w], [w, 0]]`.
    constraint_mode: Literal["traceless", "antisymmetric"] = "traceless"


MethodConfig = Annotated[
    SerializeAsAny[MethodConfigBase], BeforeValidator(METHOD_CONFIGS.validate)
]
"""The ``method`` block: the model that its ``type`` selects among
:data:`METHOD_CONFIGS`, which the built-in methods fill and a plugin adds to."""

EquilibriumOutputLayoutName = Literal["scalar", "vector_2"]


class RenormalizationConfig(BaseModel):
    """The map from the raw output of a method to the equilibrium populations."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    # The registered form: `identity` returns the raw output, `exponential` its
    # exponential, and `softmax` the zeroth moment times a softmax over the lattice.
    form: str
    # The orders of the moments that a correction gives the populations, such as `[1]`.
    # The correction can make a population negative.
    correct: tuple[NonNegativeInt, ...] = ()

    @field_validator("correct")
    @classmethod
    def _each_order_once(cls, orders: tuple[int, ...]) -> tuple[int, ...]:
        if len(set(orders)) != len(orders):
            raise ValueError(f"correct lists an order twice: {list(orders)}")
        return orders


@CLOSURE_CONFIGS.register
class LearnedClosure(ClosureConfigBase):
    """The learned equilibrium: a method plus a required renormalization."""

    # The tag that selects this config in `CLOSURE_CONFIGS`.
    type: Literal["learned_equilibrium"] = "learned_equilibrium"
    # The network that computes the raw output. Its `type` names the method, and the
    # other keys are the settings of that method.
    method: MethodConfig
    # The map from the raw output of the method to the equilibrium populations. The
    # closure refuses an unregistered form when it is built.
    renormalization: RenormalizationConfig
    # The numeric closure that generates the targets of synthetic pretraining, as a
    # closure block. A model laid over a case fills `None` with the block of the numeric
    # closure it replaces, so the targets keep its settings: the shallow-water
    # `physics_type` and the solve of a Levermore closure. The `input_observables`,
    # `input_dists` and `output_dists` of this closure replace those of the block when
    # it states them.
    reference_equilibrium: ClosureConfig | None = None
    # The shape of the method output. `scalar` is `(B, Q, *spatial)`. `vector_2` adds a
    # component axis of size 2 after the batch axis. The MHD `Gmag` methods use it.
    output_layout: EquilibriumOutputLayoutName = "scalar"

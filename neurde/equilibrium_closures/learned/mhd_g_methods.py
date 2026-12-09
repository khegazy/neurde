# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Define the equilibrium methods of the magnetic ``Gmag`` population of lattice MHD.

Three methods share a coefficient network and a basis network and return the vector
output layout ``(B, 2, Q, *spatial)``. They are ``mhd_g_percomp_coeff``,
``mhd_g_shared_coeff_vec_head`` and ``mhd_g_traceless2x2``.
``reshape_vector_method_output`` puts their output in that layout.

The methods stay out of ``mlp.py`` because their output has a component axis.
``VectorEquilibriumRenormalization`` consumes it, and the scalar renormalizations do
not.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from torch import nn

from neurde.config.components.learned_closure import (
    MhdGPercompCoeffMethodConfig,
    MhdGSharedCoeffVecHeadMethodConfig,
    MhdGTraceless2x2MethodConfig,
)
from neurde.utils.ml.layers import DenseNet
from neurde.utils.tensor import get_shape
from neurde.utils.validate import require_choice

from .method import EquilibriumMethod
from .registry import register_equilibrium_method

if TYPE_CHECKING:
    from neurde.context.numeric import Numeric


def reshape_vector_method_output(
    g: torch.Tensor, batch_size: int, spatial_dims: tuple[int, ...]
) -> torch.Tensor:
    """
    Reshape a flat vector output to the vector output layout.

    Args:
        g: The output of the cells, shape ``(N, 2, Q)``, with ``N`` the product of the
            batch size and the spatial sizes.
        batch_size: Batch size ``B``.
        spatial_dims: The spatial sizes, in the order of the cell flattening.

    Returns:
        The output, shape ``(B, 2, Q, *spatial)``.
    """
    q = g.shape[-1]
    return g.reshape(batch_size, *spatial_dims, 2, q).movedim(-2, 1).movedim(-1, 2)


@register_equilibrium_method("mhd_g_percomp_coeff")
class MhdGPercompCoeffMethod(EquilibriumMethod[MhdGPercompCoeffMethodConfig]):
    """
    The ``mhd_g_percomp_coeff`` method: coefficients per component, shared basis.

    Args:
        model_config: The method config.
        n_dims: Number of spatial dimensions. The method ignores it.
        numeric: The dtype and device of the layers.
        input_feature_channels: Number of input feature channels. The method ignores it,
            because the layer widths of *model_config* already carry the count.
    """

    model_config: MhdGPercompCoeffMethodConfig

    def __init__(
        self,
        model_config: MhdGPercompCoeffMethodConfig,
        n_dims: int,
        *,
        numeric: Numeric,
        input_feature_channels: int | None = None,
    ) -> None:
        super().__init__()
        del n_dims, input_feature_channels
        self.model_config = model_config
        cfg = self.model_config
        self.coeff_x = DenseNet(
            cfg.coeff_layers,
            cfg.activation,
            dtype=numeric.dtype,
            device=numeric.device,
        )
        self.coeff_y = DenseNet(
            cfg.coeff_layers,
            cfg.activation,
            dtype=numeric.dtype,
            device=numeric.device,
        )
        self.basis = DenseNet(
            cfg.basis_layers,
            cfg.activation,
            dtype=numeric.dtype,
            device=numeric.device,
        )

    def forward(
        self, features: torch.Tensor, lattice: torch.Tensor, n_dims: int
    ) -> torch.Tensor:
        """
        Return the contraction of each component's coefficients with the shared basis.

        Args:
            features: The input features, shape ``(B, C, *spatial)``, with ``C`` the
                number of input feature channels.
            lattice: The lattice velocities, shape ``(Q, D)``.
            n_dims: Number of spatial dimensions ``D``.

        Returns:
            The output, shape ``(B, 2, Q, *spatial)``.
        """
        features = self._align_features(features)
        batch_size, _, _, spatial_dims = get_shape(features, n_dims)
        flat = features.transpose(0, 1).flatten(start_dim=1).transpose(0, 1)
        cx = self.coeff_x(flat)
        cy = self.coeff_y(flat)
        phi = self.basis(lattice.to(device=flat.device, dtype=flat.dtype))
        gx = torch.einsum("np,qp->nq", cx, phi)
        gy = torch.einsum("np,qp->nq", cy, phi)
        gx = torch.reshape(gx, (batch_size, *spatial_dims, gx.shape[-1])).movedim(-1, 1)
        gy = torch.reshape(gy, (batch_size, *spatial_dims, gy.shape[-1])).movedim(-1, 1)
        return torch.stack([gx, gy], dim=1)


@register_equilibrium_method("mhd_g_shared_coeff_vec_head")
class MhdGSharedCoeffVecHeadMethod(
    EquilibriumMethod[MhdGSharedCoeffVecHeadMethodConfig]
):
    """
    The ``mhd_g_shared_coeff_vec_head`` method with a ``2 x p`` mixing matrix.

    The mixing matrix ``W`` combines the shared coefficients and the basis of each
    component.

    Args:
        model_config: The method config.
        n_dims: Number of spatial dimensions. The method ignores it.
        numeric: The dtype and device of the layers.
        input_feature_channels: Number of input feature channels. The method ignores it,
            because the layer widths of *model_config* already carry the count.

    Raises:
        ValueError: If the last coefficient layer and the last basis layer differ in
            width.
    """

    model_config: MhdGSharedCoeffVecHeadMethodConfig

    def __init__(
        self,
        model_config: MhdGSharedCoeffVecHeadMethodConfig,
        n_dims: int,
        *,
        numeric: Numeric,
        input_feature_channels: int | None = None,
    ) -> None:
        super().__init__()
        del n_dims, input_feature_channels
        self.model_config = model_config
        cfg = self.model_config
        coeff_layers = cfg.coeff_layers
        basis_layers = cfg.basis_layers
        p = coeff_layers[-1]
        if basis_layers[-1] != p:
            raise ValueError(
                "mhd_g_shared_coeff_vec_head requires coeff_layers[-1] == "
                "basis_layers[-1], "
                f"got {coeff_layers[-1]} vs {basis_layers[-1]}"
            )
        self.coeff = DenseNet(
            coeff_layers,
            cfg.activation,
            dtype=numeric.dtype,
            device=numeric.device,
        )
        self.basis = DenseNet(
            basis_layers,
            cfg.activation,
            dtype=numeric.dtype,
            device=numeric.device,
        )
        self.W = nn.Parameter(
            torch.empty(2, p, dtype=numeric.dtype, device=numeric.device)
        )
        nn.init.xavier_uniform_(self.W)

    def forward(
        self, features: torch.Tensor, lattice: torch.Tensor, n_dims: int
    ) -> torch.Tensor:
        """
        Return the contraction of the mixing matrix, coefficients and basis.

        Args:
            features: The input features, shape ``(B, C, *spatial)``, with ``C`` the
                number of input feature channels.
            lattice: The lattice velocities, shape ``(Q, D)``.
            n_dims: Number of spatial dimensions ``D``.

        Returns:
            The output, shape ``(B, 2, Q, *spatial)``.
        """
        features = self._align_features(features)
        batch_size, _, _, spatial_dims = get_shape(features, n_dims)
        flat = features.transpose(0, 1).flatten(start_dim=1).transpose(0, 1)
        lam = self.coeff(flat)
        phi = self.basis(lattice.to(device=flat.device, dtype=flat.dtype))
        g = torch.einsum("ak,nk,qk->naq", self.W, lam, phi)
        return reshape_vector_method_output(g, batch_size, spatial_dims)


@register_equilibrium_method("mhd_g_traceless2x2")
class MhdGTraceless2x2Method(EquilibriumMethod[MhdGTraceless2x2MethodConfig]):
    """
    The ``mhd_g_traceless2x2`` method: a backbone with a ``2 x 2`` head.

    The backbone is the coefficient network, the basis network and the mixing matrix of
    ``mhd_g_shared_coeff_vec_head``. The head maps the features of each cell to the
    entries of a ``2 x 2`` matrix that acts on the two backbone components. In
    ``traceless`` mode the head gives three numbers ``a, b, c`` and the matrix is
    ``[[a, b], [c, -a]]``. In ``antisymmetric`` mode the head gives one number ``omega``
    and the matrix is ``[[0, -omega], [omega, 0]]``.

    Args:
        model_config: The method config. Its ``constraint_mode`` is ``traceless`` or
            ``antisymmetric``.
        n_dims: Number of spatial dimensions. The method ignores it.
        numeric: The dtype and device of the layers.
        input_feature_channels: Number of input feature channels. The method ignores it,
            because the layer widths of *model_config* already carry the count.

    Raises:
        ValueError: If the last coefficient layer and the last basis layer differ in
            width. Also if the last head layer is not 3 in ``traceless`` mode or 1 in
            ``antisymmetric`` mode. An unknown ``constraint_mode`` raises ``ValueError``
            too.
    """

    model_config: MhdGTraceless2x2MethodConfig

    def __init__(
        self,
        model_config: MhdGTraceless2x2MethodConfig,
        n_dims: int,
        *,
        numeric: Numeric,
        input_feature_channels: int | None = None,
    ) -> None:
        super().__init__()
        del n_dims, input_feature_channels
        self.model_config = model_config
        cfg = self.model_config
        coeff_layers = cfg.coeff_layers
        basis_layers = cfg.basis_layers
        p = coeff_layers[-1]
        if basis_layers[-1] != p:
            raise ValueError(
                "mhd_g_traceless2x2 requires coeff_layers[-1] == basis_layers[-1], "
                f"got {coeff_layers[-1]} vs {basis_layers[-1]}"
            )

        self.constraint_mode = require_choice(
            "constraint_mode",
            cfg.constraint_mode,
            ("traceless", "antisymmetric"),
        )

        head_layers = cfg.head_layers
        head_out = 3 if self.constraint_mode == "traceless" else 1
        if head_layers[-1] != head_out:
            raise ValueError(
                "mhd_g_traceless2x2 requires head_layers[-1] to match constraint_mode: "
                f"expected {head_out} for mode {self.constraint_mode}, "
                f"got {head_layers[-1]}"
            )

        self.coeff = DenseNet(
            coeff_layers,
            cfg.activation,
            dtype=numeric.dtype,
            device=numeric.device,
        )
        self.basis = DenseNet(
            basis_layers,
            cfg.activation,
            dtype=numeric.dtype,
            device=numeric.device,
        )
        self.head = DenseNet(
            head_layers,
            cfg.activation,
            dtype=numeric.dtype,
            device=numeric.device,
        )
        self.W = nn.Parameter(
            torch.empty(2, p, dtype=numeric.dtype, device=numeric.device)
        )
        nn.init.xavier_uniform_(self.W)

    def forward(
        self, features: torch.Tensor, lattice: torch.Tensor, n_dims: int
    ) -> torch.Tensor:
        """
        Return the head matrix applied to the two backbone components.

        Args:
            features: The input features, shape ``(B, C, *spatial)``, with ``C`` the
                number of input feature channels.
            lattice: The lattice velocities, shape ``(Q, D)``.
            n_dims: Number of spatial dimensions ``D``.

        Returns:
            The output, shape ``(B, 2, Q, *spatial)``.
        """
        features = self._align_features(features)
        batch_size, _, _, spatial_dims = get_shape(features, n_dims)
        flat = features.transpose(0, 1).flatten(start_dim=1).transpose(0, 1)

        lam = self.coeff(flat)
        phi = self.basis(lattice.to(device=flat.device, dtype=flat.dtype))
        g_base = torch.einsum("ak,nk,qk->naq", self.W, lam, phi)

        params = self.head(flat)
        if self.constraint_mode == "traceless":
            a = params[:, 0:1]
            b = params[:, 1:2]
            c = params[:, 2:3]
            g0 = g_base[:, 0, :]
            g1 = g_base[:, 1, :]
            out0 = a * g0 + b * g1
            out1 = c * g0 - a * g1
        else:
            omega = params[:, 0:1]
            g0 = g_base[:, 0, :]
            g1 = g_base[:, 1, :]
            out0 = -omega * g1
            out1 = omega * g0

        g = torch.stack([out0, out1], dim=1)
        return reshape_vector_method_output(g, batch_size, spatial_dims)

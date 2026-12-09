# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Hold LearnedRelaxation, the learned collision of one population as a plain network.

The network takes the pre-collision populations of a cell in and gives the
post-collision ones out. ``collision.py`` wraps it as a component of the solver. The
file stays free of the solver and the checkpoint code. So tests and the wrapper can use
the network alone.

The network is the one of [@Corbetta2023]. Learned closure ([@LaraBenitez2025, App. H.1])
takes it as its baseline. The network treats a cell alone, so the map is a
plain MLP on the ``Q`` populations. Three things make it a collision and not a regression:

- **Scale.** The populations are divided by their sum before the network and multiplied
  back after it. The sum is the density, for ``F``. So the collision is homogeneous of
  degree one whatever the weights, as a BGK relaxation is.
- **Symmetry.** The network is applied to every image of the input under the isometries
  that map the velocity set onto itself. Each image is brought back, and the outputs are
  averaged. The average is equivariant by construction. On a shifted set, the images are
  the isometries that fix the shift. A mirror of ``c + s`` is ``-c - s``, which is not a
  node. So the group is smaller than the cube's, and it can be the identity alone.
- **Conservation.** The output moves by the smallest change that restores the moments
  that the collision conserves. The change is smallest in the Euclidean norm of the
  populations. The conserved moments are the sum for ``G``, whose heat flux relaxes, and
  the sum and the momentum for ``F``. The correction of the paper ([@Corbetta2023]) changes three fixed
  populations, and the paper calls its choice not unique. The smallest change does not
  depend on the numbering of the set. It commutes with every isometry of the set, so the
  average stays equivariant. A softmax output is the other route of the paper. It is
  positive and sums to one, and it needs no correction for the sum.

The reference network has no biases (``bias=False``). Learned closure ([@LaraBenitez2025, Table 5]) counts 6059
parameters for ``9-50-50-50-9``, which includes them. The weights start from the Glorot
uniform draw, which is the default of the reference (Keras).
"""

from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import Tensor, nn

from neurde.context.numeric import Numeric
from neurde.lattice.isometry import Isometry
from neurde.utils.ml.layers import get_activation


class LearnedRelaxation(nn.Module):
    """
    The network from the pre-collision populations of a cell to the post-collision ones.

    The module docstring describes the network.

    Args:
        nodes: The velocities of the velocity set, shift included, shape ``(Q, D)``.
        numeric: The run's device, precision and guards.
        conserve_momentum: Whether the collision conserves the momentum as well as the
            sum of the populations.
        hidden: The widths of the hidden layers.
        activation: The name of the activation after each hidden layer.
        bias: Whether the linear layers have biases.
        softmax: Whether the output is a softmax, which is positive and sums to one,
            and not a linear output.
        correct: Whether to restore the conserved moments by the smallest change to the
            output.
        symmetrize: Whether to average over the isometries that map the velocity set
            onto itself.
    """

    perms: Tensor
    """The channel gathers, one per isometry of the group, shape ``(n_images, Q)``."""
    inverse_perms: Tensor
    moments: Tensor
    """The conserved moments as rows, shape ``(K, Q)``."""
    lift: Tensor
    """
    The matrix ``(M M^T)^-1 M`` of the moments ``M``, shape ``(K, Q)``.

    It gives the smallest change that moves the moments of a population by an amount.
    """

    def __init__(
        self,
        nodes: Tensor,
        *,
        numeric: Numeric,
        conserve_momentum: bool,
        hidden: Sequence[int] = (50, 50, 50),
        activation: str = "relu",
        bias: bool = True,
        softmax: bool = False,
        correct: bool = True,
        symmetrize: bool = True,
    ) -> None:
        super().__init__()
        self.numeric = numeric
        self.softmax = softmax
        self.correct = correct
        n_nodes = nodes.shape[0]
        exact = nodes.detach().to(device="cpu", dtype=torch.float64)

        group = (
            tuple(g for g in Isometry.point_group(exact.shape[1]) if g.maps_onto(exact))
            if symmetrize
            else Isometry.point_group(exact.shape[1])[:1]
        )
        perms = torch.stack([g.population_permutation(exact) for g in group])
        self.register_buffer("perms", perms.to(numeric.device))
        self.register_buffer("inverse_perms", perms.argsort(dim=1).to(numeric.device))

        rows = [numeric.ones([n_nodes])]
        if conserve_momentum:
            rows.extend(numeric.tensor(exact.T))
        moments = torch.stack(rows)
        self.register_buffer("moments", moments)
        self.register_buffer("lift", torch.linalg.solve(moments @ moments.T, moments))

        widths = [n_nodes, *hidden, n_nodes]
        layers: list[nn.Module] = []
        for i, (n_in, n_out) in enumerate(zip(widths[:-1], widths[1:], strict=True)):
            linear = nn.Linear(
                n_in, n_out, bias=bias, dtype=numeric.dtype, device=numeric.device
            )
            nn.init.xavier_uniform_(linear.weight)
            if bias:
                nn.init.zeros_(linear.bias)
            layers.append(linear)
            if i < len(widths) - 2:
                layers.append(get_activation(activation))
        self.net = nn.Sequential(*layers)

    @property
    def n_images(self) -> int:
        """The number of isometries that the output is averaged over."""
        return self.perms.shape[0]

    def forward(self, f: Tensor) -> Tensor:
        """
        Compute the collided populations from the pre-collision ones.

        Args:
            f: The pre-collision populations, shape ``(B, Q, *spatial)``.

        Returns:
            The collided populations, same shape as *f*.
        """
        n_nodes = f.shape[1]
        cells = f.movedim(1, -1).reshape(-1, n_nodes)
        scale = self.numeric.clamp_floor(cells.sum(dim=-1, keepdim=True))
        unit = cells / scale
        images = unit[:, self.perms]
        out = self.net(images)
        if self.softmax:
            out = out.softmax(dim=-1)
        if self.correct:
            out = out - ((out - images) @ self.moments.T) @ self.lift
        out = out.gather(-1, self.inverse_perms.expand_as(out)).mean(dim=1)
        return (out * scale).reshape(*f.movedim(1, -1).shape).movedim(-1, 1)

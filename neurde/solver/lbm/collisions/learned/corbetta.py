# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Hold Corbetta, the learned collision registered as ``("learned", "corbetta")``.

The file holds the network of one population, LearnedRelaxation, and the collision that
holds one network for each population it names. The network takes the pre-collision
populations of a cell in and gives the post-collision ones out. It is a plain module, so
tests can use it alone.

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

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, override

import torch
from torch import Tensor, nn

from neurde.checkpoints.site import NO_CHECKPOINTS, CheckpointSite
from neurde.config.collisions.learned.corbetta import CorbettaCollision
from neurde.config.common.lattice import LatticeConfig
from neurde.context.numeric import Numeric
from neurde.fields import Fields
from neurde.lattice.isometry import Isometry
from neurde.simulation.flop_formulas import dense_net_flops
from neurde.solver.lbm.collisions.common.collision_registry import register_collision
from neurde.solver.lbm.collisions.learned.learned_collisions import FullyLearned
from neurde.utils.ml.layers import get_activation

if TYPE_CHECKING:
    from neurde.context.context import NeurdeContext
    from neurde.lattice import Lattice
    from neurde.logging import NeurdeProcessLog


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


@register_collision("learned", method="corbetta")
class Corbetta(FullyLearned[CorbettaCollision]):
    """
    The learned collision of [@Corbetta2023]: one network for each population it names.

    It reads ``fields.dists[label]`` and writes ``fields.dists[f"{label}_collided"]``
    for each label of ``config.populations``. The network of the mass population
    conserves the momentum as well as the sum of the populations.

    Args:
        config: The configuration of the collision. Its network settings hold for every
            population it names.
        context: The run's context.
        logger: The process log of the run.
        lattices: The velocity sets of the populations, by label. Each named population
            needs one.
        lattice_config: The configuration of the lattice, which the checkpoints record.
        site: Where the collision keeps its checkpoints. The default keeps none.
    """

    supports_autocast = False
    """
    Whether the network can run under autocast. It cannot.

    The correction that restores the moments is the part that reduced precision would
    spoil. So the network stays in the dtype of the run.
    """
    networks: nn.ModuleDict
    """The network of each population of ``config.populations``, by label."""

    def __init__(
        self,
        config: CorbettaCollision,
        *,
        context: NeurdeContext,
        logger: NeurdeProcessLog,
        lattices: Mapping[str, Lattice] | None = None,
        lattice_config: LatticeConfig,
        site: CheckpointSite = NO_CHECKPOINTS,
    ) -> None:
        super().__init__(
            config,
            context=context,
            logger=logger,
            lattices=lattices,
            lattice_config=lattice_config,
            site=site,
        )
        if config.evaluate_on_filtered:
            raise ValueError(
                f"the {type(self).__name__} collision computes every cell, so that a "
                "compiled step stays whole: remove `evaluate_on_filtered` from its config"
            )
        self.networks = nn.ModuleDict(
            {
                label: LearnedRelaxation(
                    self.lattices[label].velocities,
                    numeric=self.numeric,
                    conserve_momentum=label == self.mass_label,
                    hidden=config.hidden,
                    activation=config.activation,
                    bias=config.bias,
                    softmax=config.softmax,
                    correct=config.correct,
                    symmetrize=config.symmetrize,
                )
                for label in config.populations
            }
        )
        # The BGK collide of the cells outside a filter reads the time scale.
        if self.filter is not None:
            self.reads = self.reads | {"time_scale"}
        self.to(self.numeric.device)

    def forward(
        self,
        fields: Fields,
        *,
        dist_label: str,
        state_equilibrium: torch.Tensor | None = None,
        is_normalized: bool = False,
    ) -> None:
        """
        Collide the population *dist_label* in ``fields`` by its network.

        The network acts cell by cell, on every cell. With a filter or a run mask its
        result is kept in the acting cells only (:meth:`acting_cells`), and the others
        take the BGK collide, which reads ``<dist_label>eq`` and ``time_scale``.

        Args:
            fields: The run's fields. The method writes ``{dist_label}_collided`` to
                ``fields.dists``.
            dist_label: The label of the population to collide, one of
                ``config.populations``. Another label is a ``KeyError``.
            state_equilibrium: Ignored: the network does not measure the departure from
                equilibrium.
            is_normalized: Whether *fields* is already in the solver's units, as in a
                run, whose step normalized the carrier. ``False`` normalizes it on entry
                and denormalizes it on exit (:meth:`BaseCollision.normalized`).
        """
        del state_equilibrium
        with self.normalized(fields, is_normalized=is_normalized):
            cells = self.acting_cells(fields)
            F = fields.dists[dist_label]
            collided = self.networks[dist_label](F)
            # The cells outside the acting cells take the BGK collide.
            fields.dists[f"{dist_label}_collided"] = self.scatter_acting(
                collided,
                cells,
                0.0
                if cells is None
                else F
                + (fields.dists[dist_label + "eq"] - F)
                / fields.mesoscopic["time_scale"],
            )

    @override
    def network_flops(self, n_cells: int) -> int:
        """The FLOPs of every network, once per isometry it averages over."""
        # Each network runs on every cell once per isometry. The averaging and the
        # moment correction are not counted.
        flops = 0
        for network in self.networks.values():
            assert isinstance(network, LearnedRelaxation)
            n_nodes = network.perms.shape[1]
            flops += dense_net_flops(
                [n_nodes, *self.config.hidden, n_nodes],
                n_samples=n_cells * network.n_images,
            )
        return flops

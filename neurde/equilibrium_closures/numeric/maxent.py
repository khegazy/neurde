# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Define the maximum-entropy (Levermore) equilibria: ``f_eq = w exp(lambda . basis)``.

The file is separate from the two closures. The Newton solve, its warm start, its guess
and its bookkeeping are this class's, so ``levermore.py`` and
``levermore_isothermal.py`` subclass it.

The multipliers ``lambda`` make the channels reproduce a set of moments exactly. The
file holds ``MaxentProblem``, which says what one solve asks, and ``MaxentEquilibrium``,
which runs the solve. The two closures differ in the moments and in the weights. The
isothermal one has mass and momentum and static weights. The compressible one has the
energy and the enthalpy flux and the weights of the temperature.

Both closures solve per unit density and scale the result by it. Putting the density in
the target shifts only the zeroth multiplier by ``log rho``. The convergence test is
absolute, so it would then mean ``atol / rho`` of the target. That is unreachable at a
large density and loose at a small one. The multiplier that a warm start carries would
also go stale with every change of ``rho``.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import prod
from typing import TYPE_CHECKING, ClassVar, override

import torch

from neurde.config.common.lattice import LatticeConfig
from neurde.config.components.closure import (
    LevermoreClosure,
    LevermoreIsothermalClosure,
)
from neurde.equilibrium_closures.base_equilibrium import (
    BaseEquilibrium,
)
from neurde.equilibrium_closures.numeric.maxent_solve import (
    build_maxent_basis,
    maxent_isothermal_initial_guess,
    maxent_merge_warm_start_lambdas,
    maxent_newton_solve,
    maxent_store_lambdas_state,
)
from neurde.fields import Fields
from neurde.simulation.cell_maps import CellMapProducer
from neurde.simulation.flop_formulas import (
    maxent_analytic_guess_flops,
    maxent_newton_executed_flops,
)
from neurde.simulation.flops import add_simulation_flops
from neurde.utils.newton.warm_start import BULK, LambdaWarmStart

if TYPE_CHECKING:
    from neurde.context.context import NeurdeContext
    from neurde.lattice import Lattice
    from neurde.logging import NeurdeProcessLog


@dataclass(frozen=True, slots=True)
class MaxentProblem:
    """
    What one solve asks: the moments to reproduce, per unit density, and where.

    Args:
        target: The zeroth moment and the first moment of a unit density, shape
            ``(cells, 1 + D)``.
        log_w: The logarithm of the channel weights. Shape ``(Q,)`` when the weights are
            static, else ``(cells, Q)``.
        density: What the solved distribution is scaled by, shape ``(cells,)``.
        batch_size: Batch size ``B`` of the fields.
        spatial_shape: The spatial shape of the fields.
    """

    target: torch.Tensor
    log_w: torch.Tensor
    density: torch.Tensor
    batch_size: int
    spatial_shape: tuple[int, ...]


class MaxentEquilibrium[ConfigT: LevermoreClosure | LevermoreIsothermalClosure](
    CellMapProducer, BaseEquilibrium[ConfigT]
):
    """
    A closure that solves for the maximum-entropy distribution of its moments.

    A subclass implements :meth:`problem`. The class builds the basis
    ``[1, c_x, c_y, ...]``, runs the Newton solve and keeps the warm start. The Newton
    settings come from the config.

    Args:
        population_label: Label of the population that the equilibrium belongs to.
        model_config: The Levermore closure config. It sets the Newton solve.
        lattice_config: Config that the constructor builds the lattice from when
            *lattice* is ``None``.
        lattice: A built lattice to share. ``None`` builds one from *lattice_config*.
        logger: The process logger.
        context: The run's context.
        equilibrium_key: Key in ``fields.dists`` that ``equilibrium`` writes. ``None``
            selects ``{label}eq``.

    Attributes:
        cell_local: True. The equilibrium of a cell depends on the observables of that cell
            alone.
        tag: The closure's name in the flop tags and the step statistics.
    """

    cell_local = True
    tag: ClassVar[str]
    _basis: torch.Tensor

    def __init__(
        self,
        population_label: str,
        model_config: ConfigT,
        lattice_config: LatticeConfig,
        lattice: Lattice | None = None,
        *,
        logger: NeurdeProcessLog,
        context: NeurdeContext,
        equilibrium_key: str | None = None,
    ) -> None:
        super().__init__(
            population_label=population_label,
            model_config=model_config,
            lattice_config=lattice_config,
            lattice=lattice,
            logger=logger,
            context=context,
            equilibrium_key=equilibrium_key,
        )
        cfg = self.model_config

        self.cell_map_key = f"{population_label}_newton_iters"
        self.max_iterations = cfg.max_iterations
        self.atol = cfg.atol
        self.delta_clip = cfg.delta_clip
        self.line_search_steps = cfg.line_search
        self.initial_guess = cfg.initial_guess
        self.jacobian_reg = (
            cfg.jacobian_reg if cfg.jacobian_reg is not None else self.numeric.eps
        )
        self.lambda_clamp = cfg.lambda_clamp

        self.register_buffer(
            "_basis",
            build_maxent_basis(self.lattice, self.numeric),
        )

    def problem(self, fields: Fields) -> MaxentProblem:
        """
        Return the moments of *fields* that the distribution must reproduce.

        A subclass implements this method.

        Args:
            fields: The carrier. The method reads its observables.

        Returns:
            The problem of the solve.

        Raises:
            NotImplementedError: Always. The base class defines no problem.
        """
        raise NotImplementedError

    @override
    def edge_ratio(self, fields: Fields) -> torch.Tensor:
        """
        Return how far the moments of each state lie from the edge of the hull.

        A maximum-entropy solution with positive weights exists exactly when the flux
        per unit of the zeroth moment lies inside the convex hull of the lattice
        velocities. The lattices of the solve are products of one set of nodes per axis,
        so the hull is a box. The ratio is the largest, over the axes, of the distance of
        the flux from the middle of the box in units of its half-width.

        Args:
            fields: The carrier. The method reads its observables.

        Returns:
            The ratio of each cell, shape ``(B, 1, *spatial)``.

        Raises:
            NotImplementedError: If the nodes of the lattice are not a product of one
                set of nodes per axis, so that the hull is not a box.
        """
        nodes = self._basis[:, 1:]
        axes = [axis.unique() for axis in nodes.unbind(dim=1)]
        if prod(axis.numel() for axis in axes) != nodes.shape[0]:
            raise NotImplementedError(
                f"The {self.lattice.name!r} lattice is not a product of one set of "
                "nodes per axis, so its hull is not a box."
            )
        low = torch.stack([axis.amin() for axis in axes])
        high = torch.stack([axis.amax() for axis in axes])
        problem = self.problem(fields)
        flux = problem.target[:, 1:] / problem.target[:, :1]
        ratio = ((flux - 0.5 * (high + low)) / (0.5 * (high - low))).abs().amax(dim=1)
        return ratio.reshape(problem.batch_size, 1, *problem.spatial_shape)

    @torch.compiler.disable
    def equilibrium(
        self, fields: Fields, *, warm_start: str | LambdaWarmStart | None = BULK
    ) -> None:
        """
        Write the maximum-entropy equilibrium to ``fields.dists``.

        The method asks the subclass for the problem. It starts from the warm start in
        the cells that converged at the previous step. Elsewhere it starts from the
        fallback, zeros or the closed-form multipliers of the mass and the mean
        velocity. It runs the damped Newton solve, scales the result by the density and
        stores the multipliers for the next step. It also records the FLOP count and the
        solve statistics.

        Args:
            fields: The carrier. The method reads its observables and writes its
                populations in place.
            warm_start: Where the solve starts from, as :meth:`resolve_warm_start` reads
                it.
        """
        carry = self.resolve_warm_start(warm_start)
        problem = self.problem(fields)
        target, density = problem.target, problem.density
        num_cells, num_constraints = target.shape
        dims = num_constraints - 1
        basis = self._basis.to(device=density.device, dtype=density.dtype)

        if self.initial_guess == "analytic":
            # The closed-form multipliers of the target's own mass and mean velocity.
            mass = target[:, :1]
            fallback = maxent_isothermal_initial_guess(
                mass.squeeze(1),
                target[:, 1:] / mass,
                problem.log_w,
                basis,
                floor=self.numeric.floor,
            )
            add_simulation_flops(
                self,
                f"equilibrium/{self.label}/{self.tag}_guess",
                maxent_analytic_guess_flops(
                    n_cells=num_cells, lattice_q=self.lattice.Q, spatial_dim=dims
                ),
            )
        else:
            fallback = torch.zeros_like(target)

        lambdas_init = maxent_merge_warm_start_lambdas(
            carry,
            fallback,
            batch_size=problem.batch_size,
            spatial_shape=problem.spatial_shape,
            num_constraints=num_constraints,
        )
        lambdas, feq_flat, stats, converged_mask, cell_iters = maxent_newton_solve(
            problem.log_w,
            basis,
            target,
            lambdas_init,
            max_iterations=self.max_iterations,
            atol=self.atol,
            delta_clip=self.delta_clip,
            line_search_steps=self.line_search_steps,
            jacobian_reg=self.jacobian_reg,
            lambda_clamp=self.lambda_clamp,
        )
        self.publish_cell_map(
            fields,
            cell_iters.reshape(problem.batch_size, 1, *problem.spatial_shape),
        )
        add_simulation_flops(
            self,
            f"equilibrium/{self.label}/{self.tag}",
            maxent_newton_executed_flops(
                lattice_q=self.lattice.Q,
                n_constraints=num_constraints,
                residual_cell_evals=stats.residual_cell_evals,
                newton_cell_bodies=stats.newton_cell_bodies,
            )
            + num_cells * self.lattice.Q,  # the density rescale of feq
        )

        feq_flat = feq_flat * density.unsqueeze(1)
        feq = feq_flat.reshape(
            problem.batch_size, *problem.spatial_shape, self.lattice.Q
        )
        fields.dists[self.equilibrium_key] = torch.movedim(feq, -1, 1)

        maxent_store_lambdas_state(
            carry,
            lambdas,
            batch_size=problem.batch_size,
            spatial_shape=problem.spatial_shape,
            num_constraints=num_constraints,
            converged_mask=converged_mask,
        )

        sim_stats = self.simulation_statistics
        if sim_stats is not None:
            sim_stats.record(f"lbm.{self.tag}", stats.pending(num_cells))

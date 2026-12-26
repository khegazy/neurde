# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Entropic multi-relaxation (KBC) collision.

The file holds the collision and its split of the departure, as the base :class:`KBC`,
and the base of the learned realizations, :class:`LearnedKBC`. A realization sets
``gamma``: the closed form in ``numeric/closed_form.py``, registered under
``("KBC", "closed_form")``, or a network in ``learned/``. Neither base is registered.

The collision splits the populations of a cell into three parts. The conserved part is
``k``. The shear part ``s`` is the deviatoric stress. The part ``h`` carries every other
moment, including the trace of the stress. The collision over-relaxes ``s`` at the rate
the physics asks for. It relaxes ``h`` at one rate per cell and step, which the entropy
fixes ([@Karlin2014; @Bosch2015, Sec. III])::

    f' = f - beta (2 ds + gamma dh),    beta = 1 / (2 tau),

with ``ds = s - s_eq`` and ``dh = h - h_eq = f - f_eq - ds``. The value ``gamma = 2`` is
BGK. The scale ``gamma`` is the root of the entropy condition [@Bosch2015, Eq. 37]::

    sum_i dh_i ln(1 + ((1 - beta gamma) dh_i - (2 beta - 1) ds_i) / f_eq_i) = 0,

The closed form takes the root at the first order in ``ds / f_eq`` and ``dh / f_eq``
[@Bosch2015, Eq. 39], which is explicit::

    gamma = 1 / beta - (2 - 1 / beta) <ds|dh> / <dh|dh>,    <X|Y> = sum_i X_i Y_i / f_eq_i.

The shear viscosity is that of the physics, ``nu = cs^2 (tau - 1/2)``. The bulk
viscosity ``xi = cs^2 (1 / (gamma beta) - 1/2)`` [@Bosch2015, Eq. 36] moves with ``gamma``,
because the trace is in ``h``. These are KBC-N1 and KBC-C1 [@Bosch2015].

The shear part is the Hermite expansion of the departure with the order-2 moments
replaced by their deviator. It holds for any product velocity set of at least three
nodes per axis
(:func:`~neurde.solver.lbm.collisions.common.moment_bases.product_hermite`). The modes
are the off-diagonal ones ``He_1(x_a) He_1(x_b)`` and the diagonal ones with their mean
taken out. On D2Q9 that is the natural-moment ``D`` of [@Bosch2015], which uses the
monomial moments ``x^p y^q``. The two projections are the same to rounding. On D3Q27
they are not. The Hermite modes are orthogonal under the lattice weights and the
monomials are not. So the two projections onto the same stress differ, by up to 0.14 in
an entry of the ``(Q, Q)`` matrix. The KBC-N1 of [@Bosch2015, Table I], with its
partition, is not what this file builds.

The setting ``basis: central_hermite`` takes the stress about the velocity ``w`` of the
populations instead, relative to the shift of the lattice. It is the analogue of the
KBC-C models [@Bosch2015]. The moments about ``w`` of the order-2 modes are those at
rest. The shift to ``w`` adds multiples of the mass and the momentum, which a departure
does not have. So the shear part is the deviatoric stress at rest, carried to the
rest-frame modes of the central one. The carrier is the triangular shift per axis by
``-w``. The Hermite polynomials are an Appell sequence, as in the central MRT collision.
That adds the third and fourth order departure that follows the stress with the flow.

The collision needs a positive equilibrium, because the entropic scalar product divides
by ``f_eq``. So it needs the entropic closure. Mass and momentum are conserved to
rounding for any ``gamma``. The collision takes a single isothermal population. A Guo
force is taken against the equilibrium of the moments of the populations themselves. The
shift of the equilibrium by its half step relaxes at ``2 beta`` (:meth:`KBC.forward`).
In the departure it would relax at ``beta gamma``.

A realization sets ``gamma``
(:class:`~neurde.solver.lbm.collisions.kbc.numeric.closed_form.KBCClosedForm`, or a
learned one). The collision splits the departure and leaves the two entropic scalar
products that the closed form needs, ``<ds|dh>`` and ``<dh|dh>``. They are all of the
partition that a ``gamma`` depends on. The realization writes ``gamma`` as the
``entropic_scale``. The value 2 is BGK, as the scale of the entropic BGK collision is.
"""

from __future__ import annotations

from collections.abc import Mapping
from math import prod
from typing import TYPE_CHECKING, ClassVar, override

import torch

from neurde.config.collisions.common.moment_bases import MRTBasis
from neurde.config.collisions.kbc.kbc import KBCCollision, LearnedKBCCollision
from neurde.fields import Fields
from neurde.fields.variables.spec import VariableSpec, mesoscopic
from neurde.kinetic.populations import Relaxes
from neurde.lattice import Lattice
from neurde.simulation.flop_formulas import bgk_collision_flops
from neurde.simulation.flops import add_simulation_flops
from neurde.solver.lbm.collisions.common.base_collision import BaseCollision
from neurde.solver.lbm.collisions.common.learned_collision import (
    LearnedCollision,
)
from neurde.solver.lbm.collisions.common.moment_bases import (
    ProductHermite,
    product_hermite,
    shift_along_axis,
)

if TYPE_CHECKING:
    from neurde.context.context import NeurdeContext
    from neurde.data.sample import PhysicsBuckets
    from neurde.logging import NeurdeProcessLog

POPULATION = "F"
"""The one population that the collision takes: the single isothermal one."""


def shear_modes(lattice: Lattice) -> tuple[ProductHermite, list[int], torch.Tensor]:
    """
    Build the shear modes of a lattice.

    The ``S = D (D + 1) / 2`` rows are the Hermite modes of order 2. The diagonal ones
    come first, then the off-diagonal ones. The deviator subtracts the mean of the
    diagonal modes, so the trace stays in ``h``. A lattice with fewer than three nodes
    per axis has no such mode, and the call raises ``ValueError``.

    Args:
        lattice: The velocity set. It must be a product set.

    Returns:
        The triple ``(hermite, rows, deviator)``. ``hermite`` holds the Hermite moments
        of the lattice. ``rows`` lists the ``S`` rows of order 2. ``deviator`` is the
        ``(S, S)`` float64 matrix that takes the moments of those rows to the deviatoric
        stress.
    """
    hermite = product_hermite(lattice)
    D = hermite.D
    exponents = [tuple(int(k) for k in name.split("_")[1:]) for name in hermite.names]

    def mode(*axes: int) -> int:
        wanted = tuple(sum(1 for a in axes if a == d) for d in range(D))
        if wanted not in exponents:
            raise ValueError(
                f"{lattice.name} has no Hermite mode {wanted}, so no stress: the KBC "
                "collision needs at least three nodes per axis."
            )
        return exponents.index(wanted)

    rows = [mode(a, a) for a in range(D)]
    rows += [mode(a, b) for a in range(D) for b in range(a + 1, D)]
    deviator = torch.eye(len(rows), dtype=torch.float64)
    deviator[:D, :D] -= 1.0 / D
    return hermite, rows, deviator


class KBC[ConfigT: KBCCollision](BaseCollision[ConfigT]):
    """
    The KBC collision of the single isothermal population.

    A realization writes :meth:`entropic_scale`, which sets ``gamma`` of every cell.

    Args:
        config: The ``collision:`` block. Its ``basis`` selects the stress about the
            flow velocity.
        context: The run's context.
        logger: The process log of the run.
        lattices: The lattice of each population, by label. It must hold ``F``.

    Raises:
        ValueError: If ``lattices`` has no ``F``, or the lattice has fewer than two
            dimensions.

    Attributes:
        reads_state_equilibrium: True. The collision splits the departure into a shear
            part and the rest. It takes their entropic scalar products from the
            departure against the equilibrium of the moments of the populations. Against
            an equilibrium that a force has shifted, the half step would fall in the
            rest. It would relax at ``beta gamma``, where a Guo source assumes the
            viscous rate.
        relaxes: ``"mass"``. The split and the scalar products are defined for one mass
            population alone. A physics with an energy or a field population is refused.
            No two-population KBC is published, and the sources assume BGK.
        central: Whether the stress is taken about the velocity of the populations.
        shear_forward: The deviatoric stress modes of a departure, shape ``(S, Q)``.
        shear_inverse: The populations of a unit of each mode. In the frame of the
            lattice the shape is ``(Q, S)`` and the modes are the stress modes. When
            central the shape is ``(Q, Q)`` and the modes are the Hermite modes.
        shear_rows: The order-2 modes among the Hermite ones, shape ``(S,)``.
        nodes: The abscissae of the lattice before its shift, shape ``(Q, D)``. The
            central stress uses them.
        dimension: The number of spatial axes.
        nodes_per_axis: The number of velocity nodes along each axis.
        inverse_root_temperature: The value ``1 / sqrt(theta)``, with ``theta`` the
            reference temperature of the lattice.
    """

    reads_state_equilibrium = True

    relaxes: Relaxes = "mass"

    accepts_filter: ClassVar[bool] = True
    gathers_acting = False
    """
    The KBC collision accepts a filter: a cell outside the acting cells takes the
    closed-form ``gamma`` with the contraction bound (:meth:`bounded_gamma`).
    """

    central: bool
    shear_forward: torch.Tensor
    shear_inverse: torch.Tensor
    shear_rows: torch.Tensor
    nodes: torch.Tensor
    dimension: int
    nodes_per_axis: int
    inverse_root_temperature: float

    def __init__(
        self,
        config: ConfigT,
        *,
        context: NeurdeContext,
        logger: NeurdeProcessLog,
        lattices: Mapping[str, Lattice] | None = None,
    ) -> None:
        super().__init__(config, context=context, logger=logger, lattices=lattices)
        if lattices is None or POPULATION not in lattices:
            raise ValueError("The KBC collision works in moments of the lattice.")
        lattice = lattices[POPULATION]
        if lattice.D < 2:
            raise ValueError("The KBC collision splits the stress, which needs D >= 2.")
        hermite, rows, deviator = shear_modes(lattice)
        self.central = config.basis == MRTBasis.CENTRAL_HERMITE
        self.dimension, self.nodes_per_axis = hermite.D, hermite.n
        self.inverse_root_temperature = hermite.inverse_root_temperature
        self.register_buffer("shear_rows", torch.tensor(rows))
        self.register_buffer("nodes", self.numeric.tensor(hermite.nodes))
        inverse = hermite.inverse if self.central else hermite.inverse[:, rows]
        self.register_buffer(
            "shear_forward", self.numeric.tensor(deviator @ hermite.forward[rows])
        )
        self.register_buffer("shear_inverse", self.numeric.tensor(inverse))

    @classmethod
    @override
    def variables(cls, D: int) -> tuple[VariableSpec, ...]:
        """
        Return ``gamma`` and the two entropic scalar products of the split.

        The owner is the family's, so that every realization declares the same
        variables.

        Args:
            D: The number of spatial dimensions.

        Returns:
            The specs of ``entropic_scale``, ``kbc_shear_ghost`` and ``kbc_ghost_ghost``.
        """
        del D
        return (
            mesoscopic("entropic_scale", owner=KBC.__name__, record=True),
            mesoscopic("kbc_shear_ghost", owner=KBC.__name__),
            mesoscopic("kbc_ghost_ghost", owner=KBC.__name__),
        )

    def entropic_scale(self, fields: Fields) -> None:
        """
        Write ``gamma`` of every cell into ``fields.mesoscopic["entropic_scale"]``.

        The method runs inside :meth:`measuring`. Inside a run, the split has left the
        two scalar products ``kbc_shear_ghost`` and ``kbc_ghost_ghost`` on the fields.

        Args:
            fields: The run's fields.

        Raises:
            NotImplementedError: Always. A realization overrides the method.
        """
        raise NotImplementedError

    def closed_form_gamma(
        self,
        shear_ghost: torch.Tensor,
        ghost_ghost: torch.Tensor,
        time_scale: torch.Tensor,
        *,
        regularized: bool = False,
        contraction_bound: bool = False,
    ) -> torch.Tensor:
        """
        Return the closed-form ``gamma`` of the entropy condition [@Bosch2015, Eq. 39].

        The rule is ``gamma = 1 / beta - (2 - 1 / beta) <ds|dh> / <dh|dh>``, with
        ``beta = 1 / (2 tau)``. A cell with ``<dh|dh> = 0`` is at equilibrium or at its
        shear part. There ``dh = 0`` and ``gamma`` is moot, so ``<dh|dh>`` is floored. The
        collision multiplies the higher-order part by ``1 - beta gamma`` at each step. The
        contraction bound keeps ``gamma`` where that factor is at most 1 in magnitude,
        that is ``0 <= beta gamma <= 2``. The paper has no such bound. The regularized
        rule is ``gamma = 1 / beta``. The method takes tensors, so that it runs on the
        whole grid and on the acting cells alike.

        Args:
            shear_ghost: The scalar product ``<ds|dh>`` of each cell.
            ghost_ghost: The scalar product ``<dh|dh>`` of each cell.
            time_scale: The time scale ``tau``, which broadcasts to *shear_ghost*.
            regularized: Whether to use the regularized rule.
            contraction_bound: Whether to apply the contraction bound.

        Returns:
            The ``gamma`` of each cell, shape of *shear_ghost*.
        """
        # Bosch, Chikatamarla and Karlin 2015, Phys. Rev. E 92, 043309, Eq. (39).
        beta = 0.5 * torch.broadcast_to(1.0 / time_scale, shear_ghost.shape)
        if regularized:
            return 1.0 / beta
        gamma = 1.0 / beta - (2.0 - 1.0 / beta) * shear_ghost / (
            self.numeric.clamp_floor(ghost_ghost)
        )
        if contraction_bound:
            gamma = torch.minimum(gamma.clamp_min(0.0), 2.0 / beta)
        return gamma

    def bounded_gamma(self, fields: Fields) -> torch.Tensor:
        """
        Return the type's value outside the acting cells, on the whole grid.

        It is the closed-form ``gamma`` with the contraction bound
        (:meth:`closed_form_gamma`), a few products per cell. It reads the scalar
        products of the split and ``time_scale``, so it runs inside :meth:`measuring`.

        Args:
            fields: The run's fields, after the split.

        Returns:
            The ``gamma`` of each cell, shape ``(B, 1, *grid)``.
        """
        meso = fields.mesoscopic
        return self.closed_form_gamma(
            meso["kbc_shear_ghost"],
            meso["kbc_ghost_ghost"],
            meso["time_scale"],
            contraction_bound=True,
        )

    @override
    def forward(
        self,
        fields: Fields,
        *,
        dist_label: str | None = None,
        state_equilibrium: torch.Tensor | None = None,
        is_normalized: bool = False,
    ) -> None:
        """
        Collide one population with the KBC split of its departure.

        The result is ``f' = f - beta (2 ds + gamma dh) + 2 beta (feq - feq_state)``.
        Here ``ds`` and ``dh`` are the shear part and the rest of the departure from
        ``feq_state``, the equilibrium of the moments of the populations themselves.
        ``feq_state`` is ``feq`` when no force has shifted it. The shift of ``feq`` by
        the half step relaxes at ``2 beta``, the viscous rate that a Guo source assumes.
        As part of ``dh`` it would relax at ``beta gamma``. The momentum delivered per
        step would then be off by ``(gamma - 2) beta F / 2``.

        The method measures ``gamma`` (:meth:`entropic_scale`) and stores the collided
        population as ``<dist_label>_collided``.

        Called with no population, as a collision that trains alone is, the method
        measures ``gamma`` and relaxes nothing. It then splits nothing either: the split
        needs the equilibrium, which a training batch need not hold, and a learned
        realization reads its features and not the scalar products. With a filter or a
        run mask (:meth:`has_acting_cells`) it splits, because the cells outside the
        acting cells take the closed-form ``gamma`` (:meth:`bounded_gamma`); the batch then
        holds ``Feq`` and the viscous time.

        Args:
            fields: The run's fields.
            dist_label: The population to collide, which must be ``F``, or ``None`` to
                measure ``gamma`` only.
            state_equilibrium: The equilibrium of the moments of the populations.
                ``None`` means ``feq``.
            is_normalized: Whether *fields* is already in the solver's units, as in a
                run, whose step normalized the carrier. ``False`` normalizes it on entry
                and denormalizes it on exit (:meth:`BaseCollision.normalized`).

        Raises:
            NotImplementedError: If ``dist_label`` is not ``F``.
        """
        with self.normalized(fields, is_normalized=is_normalized):
            if dist_label is not None and dist_label != POPULATION:
                raise NotImplementedError(
                    f"The KBC collision takes the population {POPULATION!r} of a single "
                    f"isothermal physics; got {dist_label!r}."
                )
            # The cells outside the acting cells take the closed-form gamma, which
            # reads the split, so a measuring call splits whenever some cells do not
            # act.
            if dist_label is None and not self.has_acting_cells(fields):
                with self.measuring(fields):
                    self.entropic_scale(fields)
                return
            F = fields.dists[POPULATION]
            Feq = fields.dists[POPULATION + "eq"]
            reference = Feq if state_equilibrium is None else state_equilibrium
            departure = F - reference
            ds = (
                self.central_shear(F, departure)
                if self.central
                else torch.einsum(
                    "qs,bs...->bq...",
                    self.shear_inverse,
                    torch.einsum("sq,bq...->bs...", self.shear_forward, departure),
                )
            )
            dh = departure - ds
            fields.mesoscopic["kbc_shear_ghost"] = (ds * dh / reference).sum(
                dim=1, keepdim=True
            )
            fields.mesoscopic["kbc_ghost_ghost"] = (dh * dh / reference).sum(
                dim=1, keepdim=True
            )
            with self.measuring(fields):
                self.entropic_scale(fields)
            if dist_label is None:
                return
            beta = 0.5 * torch.broadcast_to(
                1.0 / fields.mesoscopic["time_scale"],
                (F.shape[0], 1, *F.shape[2:]),
            )
            gamma = fields.mesoscopic["entropic_scale"]
            collided = F - beta * (2.0 * ds + gamma * dh)
            if state_equilibrium is not None:
                collided = collided + 2.0 * beta * (Feq - state_equilibrium)

            n_cells = F.shape[0] * prod(F.shape[2:])
            Q, S = F.shape[1], self.shear_rows.numel()
            if self.central:
                D, n = self.dimension, self.nodes_per_axis
                extra = 4 * S * Q + 4 * Q * Q + 2 * D * (n + 2) * Q + 12 * Q
            else:
                extra = 4 * S * Q + 12 * Q
            add_simulation_flops(
                self,
                "collision/F/kbc",
                bgk_collision_flops(n_spatial_points=n_cells, lattice_q=Q)
                + n_cells * extra,
            )
            fields.dists[f"{dist_label}_collided"] = collided

    def central_shear(self, F: torch.Tensor, departure: torch.Tensor) -> torch.Tensor:
        """
        Return the deviatoric stress of a departure about the flow velocity.

        The velocity ``w`` is that of ``F`` over the shift of the lattice. The method
        sets the stress at rest on its Hermite modes. It takes them to the modes of the
        central stress by the shift by ``-w`` on each axis. It then takes the result to
        populations.

        Args:
            F: The populations, shape ``(B, Q, *spatial)``.
            departure: The departure from the reference equilibrium, shape
                ``(B, Q, *spatial)``.

        Returns:
            The shear part of the departure, shape ``(B, Q, *spatial)``.
        """
        D, n = self.dimension, self.nodes_per_axis
        batch, spatial = F.shape[0], F.shape[2:]
        w = torch.einsum("bq...,qd->bd...", F, self.nodes) / F.sum(dim=1, keepdim=True)
        scaled = w * self.inverse_root_temperature

        stress = torch.einsum("sq,bq...->bs...", self.shear_forward, departure)
        x = departure.new_zeros(departure.shape).index_copy(1, self.shear_rows, stress)
        x = x.reshape(batch, *([n] * D), *spatial)
        for d in range(D):
            x = shift_along_axis(x, -scaled[:, d], 1 + d)
        return torch.einsum(
            "qm,bm...->bq...", self.shear_inverse, x.reshape(batch, -1, *spatial)
        )


class LearnedKBC[ConfigT: LearnedKBCCollision](LearnedCollision[ConfigT], KBC[ConfigT]):
    """
    The KBC collision whose ``gamma`` a network predicts from the learned features.

    The network belongs to the realization, which runs it in :meth:`entropic_scale`, on
    the acting cells when it has a filter or a run mask (:meth:`acting_cells`). It writes
    the departure of ``gamma`` from ``gamma_init``, normalized
    (:meth:`~neurde.normalization.normalize.Normalize.feature_denormalize`). The
    normalization is fitted to the ``gamma`` of the numeric KBC that made the data.

    Args:
        config: The configuration of the learned collision.
        context: The run's context.
        logger: The process log of the run.
        lattices: The lattice of each population, by label. It must hold ``F``.
        lattice_config: The configuration of the lattice, which the checkpoints record.
        site: Where the collision keeps its checkpoints. The default keeps none.
    """

    output_channels: ClassVar[int | None] = 1

    def output_target(self, target: PhysicsBuckets) -> torch.Tensor | None:
        """
        Return the recorded quantity that the output of the network stands for.

        Args:
            target: The target of a train batch.

        Returns:
            The departure of the teacher's ``entropic_scale`` from its initial value, or
            ``None`` when the batch holds no scale.
        """
        teacher = target.mesoscopic.get("entropic_scale")
        if teacher is None:
            return None
        return teacher.to(dtype=self.numeric.dtype) - self.config.scale_bounds[1]

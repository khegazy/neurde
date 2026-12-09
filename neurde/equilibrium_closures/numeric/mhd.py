# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Define MhdFEquilibrium and MhdGEquilibrium, the Dellar equilibria of lattice MHD.

``MhdFEquilibrium`` is the fluid polynomial plus the magnetic stress.
``MhdGEquilibrium`` is the induction flux. They are the F and G populations.

The file is separate from ``linear_flux.py`` because these are the polynomial MHD form
[@Dellar2002] and not the linear-flux form. ``solver.lbm.forcing.build`` imports both
classes by name.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from neurde.config.common.lattice import LatticeConfig
from neurde.config.components.closure import MhdFClosure, MhdGClosure
from neurde.equilibrium_closures.base_equilibrium import (
    BaseEquilibrium,
)
from neurde.equilibrium_closures.registry import register_equilibrium
from neurde.fields import Fields
from neurde.utils.newton.warm_start import BULK, LambdaWarmStart

if TYPE_CHECKING:
    from neurde.context.context import NeurdeContext
    from neurde.lattice import Lattice
    from neurde.logging import NeurdeProcessLog


@register_equilibrium("mhd_f")
class MhdFEquilibrium(BaseEquilibrium[MhdFClosure]):
    """
    The F population equilibrium of lattice MHD, in any dimension ``D``.

    The equilibrium follows [@Dellar2002, Eq. 30]. It is the standard isothermal LBM
    polynomial equilibrium plus the Lorentz and Maxwell magnetic stress
    ``w/(2cs⁴) Q_i : Pi``, with ``Q_i = c_i c_i - cs² I`` and ``Pi = |B|²/2 I - B B``::

        Feq = w * rho * (1 + (c·u)/cs² + (c·u)²/(2cs⁴) - |u|²/(2cs²))
            + w/(2cs⁴) * (0.5*|B|²*|c|² - (c·B)² - cs² tr(Pi))

    Here ``w`` is the lattice weight, ``rho`` is the density, ``c`` is the link
    velocity, ``u`` is the velocity and ``B`` is the magnetic field. ``cs²`` is the
    reference temperature of the lattice.

    ``tr(Pi) = (D/2 - 1)|B|²`` vanishes in two dimensions, which is the form of
    [@Dellar2002]. In three dimensions it keeps ``sum Feq = rho`` and keeps ``sum Feq c c``
    equal to the stress.

    The equilibrium reads ``density`` ``(B, 1, *spatial)``, ``velocity``
    ``(B, D, *spatial)`` and ``magnetic_field`` ``(B, D, *spatial)``. It writes
    ``(B, Q, *spatial)``.

    Args:
        population_label: Label of the population that the equilibrium belongs to.
        model_config: The MHD F closure config.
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
        reads: The observables the equilibrium reads: ``density``, ``velocity`` and
            ``magnetic_field``.
        cs2: The reference temperature of the lattice, ``cs²``.
        cs4: The square of ``cs2``.
    """

    cell_local = True
    reads = frozenset({"density", "velocity", "magnetic_field"})

    def __init__(
        self,
        population_label: str,
        model_config: MhdFClosure,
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
        # Precompute sound-speed powers (cs² = the lattice's reference temperature)
        self.cs2 = self.lattice.reference_temperature
        self.cs4 = self.cs2 * self.cs2

    def equilibrium(
        self, fields: Fields, *, warm_start: str | LambdaWarmStart | None = BULK
    ) -> None:
        """
        Write the MHD F equilibrium to ``fields.dists``.

        Args:
            fields: The carrier. The method reads its observables and writes its
                populations in place.
            warm_start: Ignored. A closed form has no solve.
        """
        del warm_start
        observables = fields.observables
        density = observables["density"]  # (B, 1, *spatial)
        velocity = observables["velocity"]  # (B, D, *spatial)
        magnetic_field = observables["magnetic_field"]  # (B, D, *spatial)

        spatial_dims = density.shape[2:]  # e.g. (Nx, Ny)
        n_spatial = len(spatial_dims)

        # --- Lattice weights: (1, Q, 1, ..., 1) ---
        w = self.lattice.static_weights.to(device=velocity.device, dtype=velocity.dtype)
        w = w.view(1, self.lattice.Q, *([1] * n_spatial))

        inv_cs2 = 1.0 / self.cs2
        inv_cs4 = 1.0 / self.cs4

        # The links and velocity relative to the lattice shift: the lab moments are
        # the same on a shifted lattice (``sum Feq c = rho u``, the stress below).
        lattice_vel, velocity = self.lattice.peculiar_frame(velocity)
        # --- c·u : (B, Q, Nx, Ny) ---
        ci_u = torch.tensordot(velocity, lattice_vel, dims=([1], [1])).movedim(-1, 1)

        # --- |u|² : (B, 1, Nx, Ny) ---
        u_sq = torch.sum(velocity**2, dim=1, keepdim=True)

        # Standard isothermal 2nd-order polynomial equilibrium
        Feq_hydro = (
            w
            * density
            * (1.0 + ci_u * inv_cs2 + 0.5 * ci_u**2 * inv_cs4 - 0.5 * u_sq * inv_cs2)
        )

        # --- MHD magnetic stress ([@Dellar2002, Eq. 30]) ---
        # c·B : (B, Q, Nx, Ny)
        ci_B = torch.tensordot(magnetic_field, lattice_vel, dims=([1], [1])).movedim(
            -1, 1
        )

        # |B|² : (B, 1, Nx, Ny)
        B_sq = torch.sum(magnetic_field**2, dim=1, keepdim=True)

        # |c|² : (1, Q, 1, ..., 1)
        c_sq = torch.sum(lattice_vel**2, dim=1).view(
            1, self.lattice.Q, *([1] * n_spatial)
        )

        # w/(2cs⁴) * (c c : Pi - cs² tr Pi), tr Pi = (D/2 - 1)|B|²
        trace = (0.5 * self.lattice.D - 1.0) * B_sq
        Feq_mhd = (w * 0.5 * inv_cs4) * (0.5 * B_sq * c_sq - ci_B**2 - self.cs2 * trace)

        Feq = Feq_hydro + Feq_mhd

        fields.dists[self.equilibrium_key] = Feq


@register_equilibrium("mhd_g")
class MhdGEquilibrium(BaseEquilibrium[MhdGClosure]):
    """
    The G population equilibrium of lattice MHD, vector-valued, in any dimension ``D``.

    The equilibrium follows [@Dellar2002, Eq. 41]. It is one stacked output for the
    magnetic population ``Gmag``. Component ``a`` has the zeroth moment ``B_a`` and, as
    first moment, the induction flux ``Lambda_ka = u_k B_a - B_k u_a``::

        G_a,i = w_i * (B_a + (1/cs²) * c_i,k * Lambda_ka)

    In two dimensions, ``gx_i = w_i (BX + c_i,y (UY BX - UX BY) / cs²)``. Here ``w`` is
    the lattice weight, ``c`` is the link velocity, ``u`` is the velocity and ``B`` is
    the magnetic field. ``cs²`` is the reference temperature of the lattice.

    On a shifted lattice the same form holds for the integer links with the flux
    ``(u_k - S_k) B_a - B_k u_a``. Its lab-frame first moment is the induction flux.
    ``S = 0`` gives the expression above.

    The equilibrium reads ``velocity`` ``(B, n, *spatial)`` and ``magnetic_field``
    ``(B, n, *spatial)``. It writes ``(B, n, Q, *spatial)``, with the component axis 1
    and the ``Q`` axis 2. Here ``n`` is the number of components of a vector field. It
    exceeds ``D`` for a physics with out-of-plane components, whose flux still moves along
    the ``D`` axes of the grid alone.

    Args:
        population_label: Label of the population that the equilibrium belongs to.
        model_config: The MHD G closure config.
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
        reads: The observables the equilibrium reads: ``velocity`` and
            ``magnetic_field``.
        cs2: The reference temperature of the lattice, ``cs²``.
    """

    cell_local = True
    reads = frozenset({"velocity", "magnetic_field"})

    def __init__(
        self,
        population_label: str,
        model_config: MhdGClosure,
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
        self.cs2 = self.lattice.reference_temperature

    def equilibrium(
        self, fields: Fields, *, warm_start: str | LambdaWarmStart | None = BULK
    ) -> None:
        """
        Write the MHD G equilibrium to ``fields.dists``.

        Args:
            fields: The carrier. The method reads its observables and writes its
                populations in place.
            warm_start: Ignored. A closed form has no solve.
        """
        del warm_start
        observables = fields.observables
        velocity = observables["velocity"]  # (B, n, *spatial)
        magnetic_field = observables["magnetic_field"]  # (B, n, *spatial)
        axes = self.lattice.D

        spatial_dims = velocity.shape[2:]  # e.g. (Nx, Ny)
        n_spatial = len(spatial_dims)

        # Lattice weights: (1, 1, Q, 1, ..., 1)
        w = self.lattice.static_weights.view(1, 1, self.lattice.Q, *([1] * n_spatial))

        # Links and velocity relative to the lattice shift S. The first moment of the
        # lab frame, ``sum G_a c_k = u_k B_a - B_k u_a``, is ``sum G_a e_k`` plus
        # ``S_k B_a``, so the flux the integer links carry is ``v_k B_a - B_k u_a``
        # (``v = u - S``; it is the lab flux when S = 0).
        links, peculiar = self.lattice.peculiar_frame(velocity[:, :axes])
        # (B, a, k, *spatial): the component a, the axis k
        flux = magnetic_field.unsqueeze(2) * peculiar.unsqueeze(1) - velocity.unsqueeze(
            2
        ) * magnetic_field[:, :axes].unsqueeze(1)
        # sum_k e_k flux[a, k] : (B, a, Q, *spatial)
        carried = torch.einsum("qk,bak...->baq...", links, flux)

        inv_cs2 = 1.0 / self.cs2

        Geq = w * (
            magnetic_field.unsqueeze(2) + inv_cs2 * carried
        )  # (B, D, Q, *spatial)

        fields.dists[self.equilibrium_key] = Geq

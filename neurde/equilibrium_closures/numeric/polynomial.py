# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Define Polynomial, the second-order polynomial equilibrium, and its isothermal kernel.

``Polynomial`` serves an isothermal fluid and shallow water.
``compute_isothermal_polynomial_equilibrium`` is the free kernel of the isothermal form.

The file is separate because the LBM solver and the tests call the kernel directly. The
registry also loads one equilibrium per file. ``solver.lbm.solver`` and
``solver.lbm.forcing.build`` import the class.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from neurde.config.common.lattice import LatticeConfig
from neurde.config.components.closure import PolynomialClosure
from neurde.equilibrium_closures.base_equilibrium import (
    BaseEquilibrium,
)
from neurde.equilibrium_closures.registry import register_equilibrium
from neurde.fields import Fields
from neurde.lattice import Lattice
from neurde.physics_schemes.common.capabilities import ConstantTemperature
from neurde.physics_schemes.common.isothermal import IsothermalPhysics
from neurde.physics_schemes.shallow_water.parameters import (
    ShallowWaterPhysicsParameters,
)
from neurde.physics_schemes.shallow_water.shifted import (
    product_form,
    reference_pressure_over_height,
)
from neurde.simulation.flop_formulas import (
    polynomial_equilibrium_flops,
    swe_polynomial_equilibrium_flops,
)
from neurde.simulation.flops import add_simulation_flops
from neurde.utils.newton.warm_start import BULK, LambdaWarmStart

if TYPE_CHECKING:
    from neurde.context.context import NeurdeContext
    from neurde.logging import NeurdeProcessLog


def compute_isothermal_polynomial_equilibrium(
    lattice: Lattice,
    dtype: torch.dtype,
    density: torch.Tensor,
    velocity: torch.Tensor,
    temperature: torch.Tensor,
    rest: torch.Tensor | None = None,
) -> torch.Tensor:
    """
    Compute the standard second-order polynomial LBM equilibrium.

    With *rest*, the populations ``rho_0 w`` of the fluid at rest, the result is the
    equilibrium of the shifted populations ``f - rest``. This is the low precision
    capability (``solver.shifted_populations``). The result is
    ``w rho (a + b + c) + w (rho - rho_0)``. It sums in the order of
    [@Lehmann2022, Eq. 3]. The terms that are small at a low Mach number are added to
    one another. The departure of the density from ``rho_0`` is a term of its own. So
    none of them is lost to the rounding of a number near 1.

    *velocity* must already be the peculiar velocity, the lab velocity ``u`` minus any
    lattice shift. Callers use :meth:`BaseEquilibrium.equilibrium_velocity`. The
    expansion is about the unshifted link velocities. So the populations sum to ``rho``
    and carry the lab momentum ``rho u`` on the shifted lattice.

    Args:
        lattice: The velocity set.
        dtype: The dtype of the weights and the link velocities.
        density: The density, shape ``(B, 1, *spatial)``.
        velocity: The peculiar velocity, shape ``(B, D, *spatial)``.
        temperature: The temperature, shape ``(B, 1, *spatial)``.
        rest: The rest populations ``rho_0 w``, shape ``(1, Q, 1, ...)``. ``None`` gives
            the equilibrium of the whole populations.

    Returns:
        The equilibrium populations, shape ``(B, Q, *spatial)``.
    """
    spatial_dims = density.shape[2:]
    q = lattice.Q
    d = velocity.shape[1]

    u_b = velocity.unsqueeze(1)
    c_shape = [1, q, d] + [1] * len(spatial_dims)
    c = lattice.grad_abscissae.view(c_shape).to(velocity.device, dtype=dtype)
    weights = lattice.weights(temperature).to(device=density.device, dtype=dtype)

    ci_u = torch.sum(c * u_b, dim=2)
    u_sq = torch.sum(velocity * velocity, dim=1, keepdim=True)
    inv_T = 1.0 / temperature
    term1 = ci_u * inv_T
    term2 = 0.5 * term1**2
    term3 = -0.5 * u_sq * inv_T

    if rest is None:
        return weights * density * (1.0 + term1 + term2 + term3)
    return weights * density * (term1 + term2 + term3) + weights * (
        density - rest.sum(dim=1, keepdim=True)
    )


@register_equilibrium("polynomial")
class Polynomial(BaseEquilibrium[PolynomialClosure]):
    """
    The second-order polynomial equilibrium of an isothermal fluid or of shallow water.

    ``physics_type`` of the config selects the form. The value ``swe`` selects shallow
    water. Any other value selects the isothermal fluid, and an unset value means
    ``fluid``.

    Args:
        population_label: Label of the population that the equilibrium belongs to.
        model_config: The polynomial closure config.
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
        physics_type: ``swe`` or ``fluid``.
        mass: Name of the mass observable of the population model.
        reads: The observables the equilibrium reads. ``physics_type`` sets them.
        population_rest: The rest populations that shift the equilibrium when the run
            stores its populations shifted, for low precision
            (:class:`~neurde.physics_schemes.common.capabilities.ShiftedPopulations`,
            [@Lehmann2022]). ``None`` otherwise.

    Raises:
        ValueError: If ``physics_type`` is not ``swe`` and the physics pins its
            temperature but is not an isothermal physics. Also if ``physics_type`` is
            ``swe`` and the links of the lattice are not the tensor product of
            ``{-1, 0, 1}``.
    """

    cell_local = True

    population_rest: torch.Tensor | None = None

    def bind_population_rest(self, rest: torch.Tensor | None) -> None:
        """
        Set the rest populations that shift the equilibrium.

        The shift is for the low precision capability [@Lehmann2022].

        Args:
            rest: The rest populations, shape ``(1, Q, 1, ...)``. ``None`` selects the
                whole populations.

        Raises:
            ValueError: If *rest* is set and ``physics_type`` is not ``fluid``.
        """
        if rest is not None and self.physics_type != "fluid":
            raise ValueError(
                "shifted populations are written for the isothermal fluid's polynomial "
                f"equilibrium, not physics_type {self.physics_type!r}"
            )
        self.population_rest = rest

    def __init__(
        self,
        population_label: str,
        model_config: PolynomialClosure,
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

        # 1. Determine Physics Type
        # If physics_type is unset, default to "fluid" (isothermal standard)
        self.physics_type = (
            cfg.physics_type if cfg.physics_type is not None else "fluid"
        )

        # 2. Setup based on Physics Type
        physics_cls = self.context.physics_cls
        if (
            self.physics_type != "swe"
            and issubclass(physics_cls, ConstantTemperature)
            and not issubclass(physics_cls, IsothermalPhysics)
        ):
            raise ValueError(
                "the isothermal polynomial equilibrium is the Maxwellian expansion at a "
                f"sound speed, which {physics_cls.__name__} does not have (it pins its "
                "temperature but has a celerity): take `physics_type: swe`"
            )
        self.mass = physics_cls.populations.mass_observable
        self.reads = (
            frozenset({"height", "velocity"})
            if self.physics_type == "swe"
            else frozenset({self.mass, "velocity", "temperature"})
        )
        if self.physics_type == "swe" and not self.lattice.is_three_point_product:
            raise ValueError(
                "SWE polynomial equilibrium is a product of one three-node factor per "
                "axis, so it needs links that are the tensor product of {-1, 0, 1} "
                f"(D1Q3, D2Q9); {self.lattice.name} is not"
            )

    def equilibrium(
        self, fields: Fields, *, warm_start: str | LambdaWarmStart | None = BULK
    ) -> None:
        """
        Write the equilibrium of the selected form to ``fields.dists``.

        Args:
            fields: The carrier. The method reads its observables and writes its
                populations in place.
            warm_start: Ignored. A closed form has no solve.
        """
        del warm_start
        if self.physics_type == "swe":
            self._equilibrium_swe(fields)
        else:
            self._equilibrium_isothermal(fields)

    def _equilibrium_isothermal(self, fields: Fields) -> None:
        """Write the second-order polynomial equilibrium of an isothermal fluid."""
        observables = fields.observables
        velocity = self.equilibrium_velocity(fields)
        mass = observables[self.mass]
        Feq = compute_isothermal_polynomial_equilibrium(
            lattice=self.lattice,
            density=mass,
            velocity=velocity,
            temperature=observables["temperature"],
            dtype=self.numeric.dtype,
            rest=self.population_rest,
        )
        n = mass.numel()
        add_simulation_flops(
            self,
            f"equilibrium/{self.label}/polynomial",
            polynomial_equilibrium_flops(
                n_spatial_points=n,
                lattice_q=self.lattice.Q,
                spatial_dim=self.context.grid.D,
            ),
        )

        fields.dists[self.equilibrium_key] = Feq

    def _equilibrium_swe(self, fields: Fields) -> None:
        """
        Write the shallow-water equilibrium, the product form at pressure ``P0``.

        The form is [@Hosseini2025, Eqs. 20-22]: ``zeta = P0 / h + u^2``. Here
        ``P0 = theta_0 h`` or ``P0 = g h^2 / 2``, as the ``pressure_split`` of the
        physics says. The force of the physics is the pressure ``P - P0`` that the
        equilibrium leaves out.
        """
        observables = fields.observables
        height = observables["height"]
        velocity = self.equilibrium_velocity(fields)
        parameters = self.context.physics_parameters_as(
            ShallowWaterPhysicsParameters, reader="the shallow-water equilibrium"
        )
        theta = reference_pressure_over_height(
            parameters.pressure_split,
            height,
            parameters.gravity,
            self.lattice.reference_temperature,
        )
        Feq = product_form(
            height, velocity, theta + velocity**2, self.lattice.grad_abscissae
        )
        add_simulation_flops(
            self,
            f"equilibrium/{self.label}/polynomial_swe",
            swe_polynomial_equilibrium_flops(
                n_spatial_points=height.numel(),
                lattice_q=self.lattice.Q,
                spatial_dim=self.context.grid.D,
            ),
        )

        fields.dists[self.equilibrium_key] = Feq

# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Correct the populations so that a lattice carries the compressible gas.

The module defines `LatticeCorrections`, the anomaly and energy-flux compensation of the
LBM step. The populations ``F`` and ``G`` carry the moments of the gas up to the ones
the lattice cannot carry. A lattice with ``c^3 = c`` has a third moment that is the
momentum. The third moment of the Maxwellian is ``3 p v + rho v^3``
(:meth:`LatticeCorrections.anomaly`). The energy equilibrium lacks the flux of the
energy flux that the gas has (:meth:`LatticeCorrections.energy_flux_defect`). The step
corrects both. It uses the extended equilibrium [@Saadat2021] and the
heat-flux population of the Prandtl number.

Only the LBM calls the class, because the finite-volume step has no lattice to correct. The
class is a separate file, so that `physics.py`, which the LBM and the finite-volume solver both use,
does not double in size.

:meth:`LatticeCorrections.after_equilibria` differences the observables once the equilibria are
built. The ``collide`` of the physics adds the compensation populations
(:meth:`~LatticeCorrections.anomaly_compensation`,
:meth:`~LatticeCorrections.heat_flux_excess` and
:meth:`~LatticeCorrections.energy_flux_compensation`) to what ``F`` and ``G`` collided to.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from torch import Tensor

from neurde.units.relaxation import source_share, viscous_time_of

if TYPE_CHECKING:
    from neurde.fields import Fields
    from neurde.physics_schemes.compressible_fluids.physics import CompressibleFluids


class LatticeCorrections:
    """
    The corrections that the LBM step makes to the populations of a compressible gas.

    The corrected physics is a
    :class:`~neurde.physics_schemes.compressible_fluids.physics.CompressibleFluids`. The
    class is a member of that physics, built when the physics binds its lattice. It
    reads the parameters, the lattice and the stencil of the gas from that physics.

    Args:
        physics: The physics that owns the corrections.
    """

    def __init__(self, physics: CompressibleFluids) -> None:
        self.physics = physics

    def after_equilibria(self, fields: Fields) -> None:
        """
        Store the divergences that the following collision compensates.

        The observables are those from which the equilibria were just built. The method stores the
        divergence of the third-moment anomaly of the lattice, and the divergence of the defect of
        the flux tensor of the energy equilibrium.

        The divergences difference the observables over the grid. Under a decomposition that costs a
        halo exchange, which only this eager stage of the step can make.

        Args:
            fields: The fields of the run. The method writes the divergences to
                ``fields.mesoscopic``.
        """
        if self.physics.lattice.has_diagonal_third_moment_anomaly:
            fields.mesoscopic["anomaly_divergence"] = self.anomaly_divergence(fields)
        fields.mesoscopic["energy_flux_defect_divergence"] = (
            self.energy_flux_defect_divergence(fields)
        )

    def anomaly(self, fields: Fields) -> Tensor:
        """
        Return the diagonal third moment that the lattice cannot carry.

        The anomaly is ``Q~_aaa = rho v_a (1 - 3 R T) - rho v_a^3`` [@Saadat2021, Eq. 27].

        On nodes with ``c^3 = c`` the third moment of any population is its momentum ``rho v_a``. The
        third moment of the Maxwellian is ``3 p v_a + rho v_a^3``. The velocity ``v = u - s`` is the
        velocity in the frame of the lattice, in which the nodes are integers.

        Args:
            fields: The fields of the run. The method reads the observables.

        Returns:
            The anomaly, shape ``(B, D, *spatial)``.
        """
        observables = fields.observables
        shift = self.physics.lattice.shifts.to(observables["velocity"]).view(
            1, -1, *([1] * (observables["velocity"].ndim - 2))
        )
        v = observables["velocity"] - shift
        thermal = (
            self.physics.physics_parameters.R_specific * observables["temperature"]
        )
        return observables["density"] * v * (1.0 - 3.0 * thermal - v**2)

    def anomaly_divergence(self, fields: Fields) -> Tensor:
        """
        Return ``d_a Q~_aaa`` for each axis ``a`` by the central difference.

        There is no sum over ``a``.

        The formula is [@Saadat2021b, Eq. 32].

        The extended model [@Saadat2021] takes the difference first-order upwind in the flow ``u_a`` for supersonic flow
        and shocks, on a standard lattice. On the shifted lattice the central difference is the one
        that holds. In the lattice frame ``v = u - s`` the sign of the flow is not the direction in
        which information travels. The upwind difference stops the supersonic immersed-boundary
        cases that the central difference runs.

        Args:
            fields: The fields of the run.

        Returns:
            The divergence of each axis, shape ``(B, D, *spatial)``.
        """
        flux = self.anomaly(fields)
        divergence = []
        for axis in range(self.physics.lattice.D):
            before, after = self.physics.stencil.neighbours(
                flux[:, axis : axis + 1], axis, solid=fields.obstacles.get("solid_mask")
            )
            divergence.append(0.5 * (after - before))
        return torch.cat(divergence, dim=1)

    def energy_flux_defect(self, fields: Fields) -> Tensor:
        """
        Return what the energy equilibrium lacks of the flux of the energy flux.

        The defect is ``R_ab - sum_i c_ia c_ib G_eq_i``, with ``c`` the links in the lab frame.

        The flux of the gas is ``R_ab = 2 rho [(E + RT)(u_a u_b + RT delta_ab) + RT u_a u_b]``. This is ``(H + u^2 / 2) P + p u u`` [@Saadat2021, Eq. 38]. The factor 2 is the doubled energy of
        ``G``.

        An equilibrium that fixes only the energy and its flux has ``2 p C_v T`` at rest, where the
        gas has ``2 p C_p T``. The maximum-entropy equilibrium [@Tran2022, Eqs. 9 and 12] is
        one of these. The defect there is ``2 rho (RT)^2``. An equilibrium that carries ``R``, the
        product form, has no defect. A learned equilibrium is measured the same way.

        Args:
            fields: The fields of the run. The method reads the observables and ``Geq``.

        Returns:
            The defect, shape ``(B, D, D, *spatial)``.
        """
        observables = fields.observables
        density, velocity = observables["density"], observables["velocity"]
        thermal = (
            self.physics.physics_parameters.R_specific * observables["temperature"]
        )
        energy = self.physics.get_specific_energy(velocity, observables["temperature"])
        dim = velocity.shape[1]
        spatial = (1,) * (velocity.ndim - 2)
        identity = torch.eye(dim).to(velocity).view(1, dim, dim, *spatial)
        flow = torch.einsum("ba...,bc...->bac...", velocity, velocity)
        thermal, enthalpy = thermal.unsqueeze(1), (energy + thermal).unsqueeze(1)
        exact = (
            2.0
            * density.unsqueeze(1)
            * (enthalpy * (flow + thermal * identity) + thermal * flow)
        )
        links = self.physics.lattice.velocities.to(velocity)
        carried = torch.einsum("bq...,qa,qc->bac...", fields.dists["Geq"], links, links)
        return exact - carried

    def energy_flux_defect_divergence(self, fields: Fields) -> Tensor:
        """
        Return ``d_a`` of :meth:`energy_flux_defect` ``[a, b]``, summed over ``a``.

        The method uses the central difference.

        A heat flux is diffusive, so the difference is diffusive too. It adds conduction with a
        positive coefficient, which needs no upwinding to stabilize. It vanishes on the grid-scale
        checkerboard, so it never drives the mode that a Nyquist-scale equilibrium response would
        drive.

        Args:
            fields: The fields of the run.

        Returns:
            The divergence for each component ``b``, shape ``(B, D, *spatial)``.
        """
        defect = self.energy_flux_defect(fields)
        divergence = torch.zeros_like(defect[:, 0])
        for axis in range(self.physics.lattice.D):
            before, after = self.physics.stencil.neighbours(
                defect[:, axis], axis, solid=fields.obstacles.get("solid_mask")
            )
            divergence = divergence + 0.5 * (after - before)
        return divergence

    def anomaly_compensation(self, fields: Fields) -> Tensor:
        """
        Return the population that extends the equilibrium of ``F``.

        ``F`` relaxes by this population beyond its equilibrium.

        The diagonal pressure of the extended equilibrium grows by ``(tau - 1/2) / rho * d_a Q~_aaa``
        [@Saadat2021, Eqs. 28-31]. The growth cancels the third-moment anomaly of the lattice
        (:meth:`anomaly`) in the hydrodynamic limit.

        Without the population, the momentum equation is right only at ``T = T_L`` and ``u -> 0``.
        The longitudinal stress carries errors of ``(1 - 3 T)`` and ``v^2``. A diagonal shear wave
        decays at ``(1 + (1 - 3 T) / (2 T))`` times the viscosity of an axial one. A wave along a
        flow of speed ``u`` decays at a rate that grows with ``u``. The entropy mode decays 28 % too
        fast at ``u = 0.2`` and ``T = 0.2``.

        Relaxation toward ``F_eq + e`` moves ``F`` by ``e / tau``. So the population is ``e / tau``. The ``e`` adds ``(tau - 1/2) d_a Q~_aaa`` to the diagonal second moment ``sum c_a^2 F`` and nothing else. That ``e`` is the second Hermite polynomial
        ``w (c_a^2 - T_L) / (2 T_L^2)`` of each axis, exact on these nodes.

        ``tau`` is the time that the collision of the mass population applied. The extension keeps
        the size that the viscosity it was derived for has, also under a stabilizer or a subgrid
        model.

        Args:
            fields: The fields of the run. The method reads the anomaly divergence and the momentum
                time scale from ``fields.mesoscopic``.

        Returns:
            The population, shape ``(B, Q, *spatial)``.
        """
        theta = self.physics.lattice.reference_temperature
        nodes = self.physics.lattice.grad_abscissae
        second_hermite = (
            self.physics.lattice.static_weights[:, None]
            * (nodes**2 - theta)
            / (2.0 * theta**2)
        )
        applied = fields.mesoscopic["momentum_time_scale"]
        return source_share(viscous_time_of(applied)) * torch.einsum(
            "qa,ba...->bq...", second_hermite, fields.mesoscopic["anomaly_divergence"]
        )

    def energy_flux_compensation(self, fields: Fields) -> Tensor:
        """
        Return the population that extends the equilibrium of ``G``.

        ``G`` relaxes by this population beyond its equilibrium.

        The extension adds the defect to the flux of the energy flux of the equilibrium. The heat
        flux that ``G`` relaxes carries ``-(thermal_time_scale - 1/2) d_a defect_ab`` more. That
        restores the conductivity ``kappa = (thermal_time_scale - 1/2) rho C_p T`` that the Prandtl
        number asks for. [@Saadat2021, Eqs. 28-31] apply the same extension to the anomaly of ``F``.

        Relaxation toward ``G_eq + e`` moves ``G`` by ``e / thermal_time_scale``, because the heat
        flux relaxes at the thermal rate. So the population is that of the flux
        ``-(1 - 1 / (2 thermal_time_scale)) d_a defect_ab``. It is ``W c . x / T``, which carries
        exactly the flux ``x`` and no mass. It is built on the unshifted links, as
        :meth:`heat_flux_excess` is.

        Args:
            fields: The fields of the run. The method reads the defect divergence and
                ``thermal_time_scale`` from ``fields.mesoscopic``.

        Returns:
            The population, shape ``(B, Q, *spatial)``.
        """
        velocities = self.physics.lattice.grad_abscissae
        temperature = fields.observables["temperature"]
        projected = torch.tensordot(
            fields.mesoscopic["energy_flux_defect_divergence"],
            velocities,
            dims=([1], [1]),
        ).movedim(-1, 1)
        thermal_time_scale = fields.mesoscopic["thermal_time_scale"]
        return (
            -source_share(viscous_time_of(thermal_time_scale))
            * self.physics.lattice.weights(temperature)
            * projected
            / temperature
        )

    def heat_flux_excess(self, fields: Fields) -> Tensor:
        """
        Return the heat-flux excess population of ``G``.

        ``G`` relaxes by this population with the factor ``(1/tau - 1/thermal_time_scale)`` beyond ``tau``.

        The energy population [@Saadat2021, Eq. 2] relaxes at the thermal rate toward the
        quasi-equilibrium ``g*``. It differs from ``g_eq`` by the energy flux
        ``q* - q_eq = 2 u . (Pi - Pi_eq + 1/2 d_a Q~_aaa)``. This is the viscous work of the non-equilibrium stress of ``F``. It adds half of the divergence of the anomaly that the extended equilibrium carries [@Saadat2021, Eq. 46]. The factor 2 is the doubled energy of ``G``.

        ``G`` collides at ``tau`` with the rest. It then needs ``(1/tau - 1/thermal_time_scale)
        (G - g*)``. The part of that in the heat flux changes the transport. It is the population
        ``W c . (varsigma - (q* - q_eq)) / T`` for the flux ``varsigma = sum c (G - G_eq)``. The second
        moment of the weights is ``T``, so the population carries exactly that flux.

        The population is built on the nodes of the lattice and not on its shifted velocities. A
        population with a flux and no mass has the same flux in both frames. But ``W (c + s) . x / T``
        has the mass ``s . x / T``, which would add energy where the flux is.

        Args:
            fields: The fields of the run. The method reads the populations ``F``, ``G`` and
                ``Geq``, the observables and the anomaly divergence.

        Returns:
            The population, shape ``(B, Q, *spatial)``.
        """
        Pi_eq = self.get_maxwellian_momentum_flux_tensor(fields)
        stress = self.get_momentum_flux_tensor(fields) - Pi_eq
        if self.physics.lattice.has_diagonal_third_moment_anomaly:
            stress.diagonal(dim1=1, dim2=2).add_(
                0.5 * fields.mesoscopic["anomaly_divergence"].movedim(1, -1)
            )
        velocity = fields.observables["velocity"]
        quasi_flux = 2 * torch.einsum("bij...,bj...->bi...", stress, velocity)
        velocities = self.physics.lattice.grad_abscissae
        flux = torch.tensordot(
            fields.dists["G"] - fields.dists["Geq"], velocities, dims=([1], [0])
        ).movedim(-1, 1)
        temperature = fields.observables["temperature"]
        projected = torch.tensordot(
            flux - quasi_flux, velocities, dims=([1], [1])
        ).movedim(-1, 1)
        return self.physics.lattice.weights(temperature) * projected / temperature

    def get_maxwellian_momentum_flux_tensor(self, fields: Fields) -> Tensor:
        """
        Return the equilibrium momentum flux ``rho u⊗u + rho R_specific T I``.

        Args:
            fields: The fields of the run. The method reads the observables.

        Returns:
            The flux, shape ``(B, D, D, *spatial)``.
        """
        velocity = fields.observables["velocity"]
        density = fields.observables["density"]
        momentum = density * velocity
        pressure = self.physics.ideal_gas_pressure(
            density,
            fields.observables["temperature"],
            self.physics.physics_parameters.R_specific,
        )
        return torch.stack(
            [
                self.physics.momentum_flux(momentum, velocity, pressure, axis)
                for axis in range(velocity.shape[1])
            ],
            dim=2,
        )

    def get_momentum_flux_tensor(self, fields: Fields) -> Tensor:
        """
        Return the kinetic momentum-flux tensor ``Pi_ab = sum_i c_ia c_ib f_i``.

        Args:
            fields: The fields of the run. The method reads the population ``F``.

        Returns:
            The flux, shape ``(B, D, D, *spatial)``.
        """
        return torch.tensordot(
            self.physics.lattice.outer_product, fields.dists["F"], dims=[[0], [1]]
        ).movedim(2, 0)

    def tau_energy_from_momentum(self, tau_F_stab: Tensor) -> Tensor:
        """
        Return the energy time scale of the ``G`` population from the Prandtl number.

        ``tau_G = 1/2 + (tau_F_stab - 1/2) / Pr`` [@Saadat2019, Eqs. 40-41]. This is the thermal
        time of the viscous part, with the half step of the LBM added.

        Args:
            tau_F_stab: The *stabilized* momentum time scale. It is not the raw
                :meth:`get_collision_time_scale` value.

        Returns:
            The energy time scale ``tau_G``.
        """
        return 0.5 + self.physics.thermal_time(tau_F_stab - 0.5)

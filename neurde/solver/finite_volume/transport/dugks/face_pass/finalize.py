# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The tail of a face pass: raw recovery, cell-frame transform and flux assembly.

The tail recovers the raw populations from the converged bar populations. It transforms
them into the frame of each adjacent cell. Then it assembles the fluxes
[@Kallikounis2022, Eqs. 45 and 52 and Sec. II C].

The file is separate because it runs once after the corrector.
``FacePass.finalize_face_pass_fluxes`` compiles :func:`face_fluxes` as one function, and
``corrector`` does not import it.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

import torch

from neurde.fields import Fields
from neurde.forcing.energy_population import energy_population_source
from neurde.kinetic.contracts import GradPopulationContract, NodeFrame
from neurde.porous.face_flux import through_the_pores
from neurde.solver.finite_volume.collision.relaxation import recovery_coefficients
from neurde.solver.finite_volume.forcing.sources.momentum import (
    momentum_population_source,
)
from neurde.solver.finite_volume.forcing.staged import TRANSFORM_HALF_STEP, StagedForce
from neurde.solver.finite_volume.physics.compressible_fluids import (
    ENERGY_POPULATION_FACTOR,
)
from neurde.solver.finite_volume.transport.dugks.face_stencil import (
    face_node_fields,
    from_face_canonical,
)
from neurde.solver.finite_volume.transport.dugks.split_flux import (
    SplitSide,
    split_face_flux,
)
from neurde.units.relaxation import step_rate

if TYPE_CHECKING:
    from neurde.context.numeric import Numeric
    from neurde.solver.finite_volume.collision.collision import FiniteVolumeCollision
    from neurde.solver.finite_volume.populations.frames import FrameMap
    from neurde.solver.finite_volume.populations.kinetics import Kinetics
    from neurde.solver.finite_volume.transport.dugks.face_pass.context import (
        FaceFluxConfig,
        FacePassContext,
    )
    from neurde.solver.finite_volume.transport.dugks.face_pass.corrector import (
        FacePassPcResult,
    )

Tensor = torch.Tensor


@dataclass(frozen=True)
class FacePassFluxResult:
    """
    The fluxes into the two cells beside a face, after the corrector.

    Args:
        flux0: Flux of each population into the cell on the low side, by label.
        flux1: Flux of each population into the cell on the high side, by label.
        pc: Corrector result that the fluxes were built from. The method
            :meth:`~neurde.solver.finite_volume.transport.dugks.face_pass.component.FacePass.between_states`
            sets it. The step does not read it.
    """

    flux0: Mapping[str, Tensor]
    flux1: Mapping[str, Tensor]
    pc: FacePassPcResult | None = None

    def in_storage_layout(self, storage_normal_dim: int) -> FacePassFluxResult:
        """
        Return this result with its fluxes in the storage layout of the mesh.

        The pass runs in the face-canonical layout. This method moves the fluxes back.

        Args:
            storage_normal_dim: Tensor axis of the face normal in the storage layout,
                counted from the end.

        Returns:
            A copy of the result with the fluxes in the storage layout.
        """
        return replace(
            self,
            flux0={
                label: from_face_canonical(flux, storage_normal_dim)
                for label, flux in self.flux0.items()
            },
            flux1={
                label: from_face_canonical(flux, storage_normal_dim)
                for label, flux in self.flux1.items()
            },
        )


def raw_from_bar(
    bar: Tensor,
    phi_eq: Tensor,
    *,
    tau: Tensor,
    dt: float | Tensor,
    source: Tensor | None = None,
) -> Tensor:
    """
    Recover the raw ``phi`` from the half-step bar variable.

    The recovery follows [@Kallikounis2022, Eq. 45]. With ``h = dt/2``, the relations ``phi_bar = phi - (h/2)(Omega + S)`` and
    ``Omega = -(phi - phi_eq)/tau`` give
    ``phi = (phi_bar + alpha phi_eq + (h/2) S) / (1 + alpha)`` with ``alpha = h/(2 tau)``.
    The source term is absent when the step staged none.

    Args:
        bar: The bar variable of the population.
        phi_eq: Equilibrium of the population.
        tau: Viscous time of the population.
        dt: Step length.
        source: Source of the population at the face. ``None`` when the step staged none.

    Returns:
        The raw population ``phi``.
    """
    a, b = recovery_coefficients(step_rate(tau, dt))
    if source is not None:
        bar = bar + TRANSFORM_HALF_STEP["face"] * dt * source
    return a * bar + b * phi_eq


def recover_raw_average_frame(
    face: Fields,
    dt: float | Tensor,
    force: StagedForce | None,
    *,
    kinetics: Kinetics,
    collision: FiniteVolumeCollision,
    added: Tensor | None = None,
) -> dict[str, Tensor]:
    """
    Recover the raw interface populations from the bar populations of a face.

    The recovery inverts [@Kallikounis2022, Eq. 45]. ``face`` carries the bar populations in ``dists`` and the state of the
    face in ``observables`` (``velocity`` and ``temperature``). The function recovers the
    density with ``conserved_from_pops`` and preserves the state ``(u, T)``. Then ``tau``,
    ``feq`` and ``geq`` write the mesoscopic and the equilibrium leaves on the same carrier.

    If the moment recovery yields a non-physical density, the function keeps the
    pre-recovery density. Bar populations of a failed PC can sum to a negative density. The
    kept density leaves ``feq`` and ``geq`` defined.

    Args:
        face: Face state. The function updates it in place.
        dt: Step length.
        force: Staged sources at the faces. ``None`` when none was staged.
        kinetics: Kinetics of the run.
        collision: The collision. It gives the viscous times and the heat flux.
        added: Viscous time that the closures add at the faces, the mean of the two cells'
            times. ``None`` without closures.

    Returns:
        The raw populations by label.
    """
    bar = kinetics.populations.subset(face.dists)
    mass = kinetics.populations.mass_observable
    rho_face = face.observables[mass]
    u_face = face.observables["velocity"]
    T_face = face.observables["temperature"]
    kinetics.conserved_from_pops(face)
    face.observables["velocity"] = u_face
    face.observables["temperature"] = T_face
    rho = face.observables[mass]
    bad_rho = (~torch.isfinite(rho)) | (rho <= 0)
    face.observables[mass] = torch.where(bad_rho, rho_face, rho)
    collision.viscous_time(face, dt, added)
    taus = collision.population_taus(face, dt)
    equilibria = kinetics.equilibrium_populations(face.observables)
    sources = (
        {}
        if force is None
        else kinetics.zeroth_sources(force.zeroth, bar)
        | kinetics.population_sources(
            None
            if force.acceleration is None
            else momentum_population_source(
                peculiar=kinetics.relative_velocities(
                    face.observables["velocity"], face.observables["temperature"]
                ),
                acceleration=force.acceleration,
                feq=equilibria[kinetics.populations.mass_label],
                temperature=face.observables["temperature"],
                r_specific=kinetics.gas_constant,
            ),
            None
            if force.energy is None
            else energy_population_source(
                force.energy,
                kinetics.lattice_for(GradPopulationContract.G).static_weights,
                alpha=ENERGY_POPULATION_FACTOR,
            ),
        )
    )
    raw = {
        label: raw_from_bar(
            bar[label],
            equilibria[label],
            tau=taus[label],
            dt=dt,
            source=sources.get(label),
        )
        for label in bar
    }
    heat = kinetics.physics.heat_flux(face, kinetics)
    if heat is not None:
        # the heat flux of the bar variable was relaxed at tau_2 in the cell's bar-plus,
        # so it is recovered at tau_2 (the shift from the recovery at tau)
        shift = (
            recovery_coefficients(step_rate(heat.tau, dt))[0]
            - recovery_coefficients(
                step_rate(face.mesoscopic[collision.mass_time_key], dt)
            )[0]
        )
        for label, part in heat.parts.items():
            raw[label] = raw[label] + shift * part
    return raw


def back_transform_to_side(
    config: FaceFluxConfig,
    *,
    face: Fields,
    face_frame: NodeFrame,
    cell: Fields,
    kinetics: Kinetics,
    frames: FrameMap,
) -> dict[str, Tensor]:
    """
    Transform the face-frame populations into the frame of one adjacent cell.

    Args:
        config: Policy snapshot of the pass.
        face: Face state. Its ``dists`` are the populations to transform.
        face_frame: Frame of the face.
        cell: Adjacent cell. Its observables give the destination frame.
        kinetics: Kinetics of the run.
        frames: Frame map.

    Returns:
        The populations in the frame of the cell, by label.
    """
    frame_cell = kinetics.frame_of(
        cell.observables["velocity"],
        cell.observables["temperature"],
        floor=config.floor,
    )
    return {
        population.label: frames.transform_populations(
            face.dists[population.label],
            face_frame,
            frame_cell,
            grad_contract=population.grad_contract,
        )
        for population in kinetics.populations.populations
    }


def face_fluxes(
    ctx: FacePassContext,
    pc: FacePassPcResult,
    *,
    numeric: Numeric,
    kinetics: Kinetics,
    frames: FrameMap,
    collision: FiniteVolumeCollision,
) -> FacePassFluxResult:
    """
    Run the tail after the corrector: raw recovery, side transforms and flux assembly.

    The tail inverts [@Kallikounis2022, Eq. 45] for the raw interface populations. It
    transforms them into each adjacent cell frame [@Kallikounis2022, Sec. II C]. It
    assembles the directional fluxes [@Kallikounis2022, Eq. 52].

    Args:
        ctx: Inputs of the pass.
        pc: State of the face after the corrector.
        numeric: Numeric of the run.
        kinetics: Kinetics of the run.
        frames: Frame map.
        collision: The collision.

    Returns:
        The fluxes into the cells on the low and the high side, by label.
    """
    vc = ctx.face.normal_axis
    config = ctx.config
    left, right = ctx.stencil.left.cell, ctx.stencil.right.cell
    raw = recover_raw_average_frame(
        pc.bar_state,
        pc.step_dt,
        ctx.force,
        kinetics=kinetics,
        collision=collision,
        added=ctx.added,
    )
    u_face = pc.bar_state.observables["velocity"]
    T_face = pc.bar_state.observables["temperature"]
    face = face_node_fields(
        observables={
            kinetics.populations.mass_observable: pc.bar_state.observables[
                kinetics.populations.mass_observable
            ],
            "velocity": u_face,
            "temperature": T_face,
        },
        dists=raw,
    )
    face_frame = kinetics.frame_of(u_face, T_face, floor=config.floor)
    walls = ctx.stencil.walls
    v0 = kinetics.population_velocities(
        left.observables["velocity"], left.observables["temperature"]
    )
    v1 = kinetics.population_velocities(
        right.observables["velocity"], right.observables["temperature"]
    )
    pops0, pops1 = [
        back_transform_to_side(
            config,
            face=face,
            face_frame=face_frame,
            cell=cell,
            kinetics=kinetics,
            frames=frames,
        )
        for cell in (left, right)
    ]
    flux0 = {label: v0[label][:, :, vc] * pops0[label] for label in pops0}
    flux1 = {label: v1[label][:, :, vc] * pops1[label] for label in pops1}
    if pc.unbridged is not None:
        low0, low1 = split_face_flux(
            frames,
            *(
                SplitSide(
                    cell.dists,
                    cell.observables["velocity"],
                    cell.observables["temperature"],
                )
                for cell in (left, right)
            ),
            axis=vc,
            floor=config.floor,
        )
        flux0 = {
            label: torch.where(pc.unbridged, low0[label], flux)
            for label, flux in flux0.items()
        }
        flux1 = {
            label: torch.where(pc.unbridged, low1[label], flux)
            for label, flux in flux1.items()
        }

    if walls is not None:
        flux0, flux1 = walls.stop_mass_flux(
            flux0,
            flux1,
            left_temperature=left.observables["temperature"],
            right_temperature=right.observables["temperature"],
            kinetics=kinetics,
        )

    if ctx.porosity is not None:
        flux0, flux1 = through_the_pores(ctx, (flux0, flux1), (v0, v1), kinetics)

    return FacePassFluxResult(flux0=flux0, flux1=flux1)

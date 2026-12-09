# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Assemble the grid sources and stage the population sources of a finite-volume step.

The file merges the IBM, physics and forcing-law sources into continuum sources. It then
turns them into population sources under the time centering and writes them to the step
scratch. It also finishes the trapezoid corrector.

It is a separate file because ``FiniteVolumeForceApplicator`` is the one object bound to a solver
and these functions hold no state of their own. The applicator imports them, and tests
drive them with a solver. The kernels they call are in ``sources/`` and ``time.py``.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from torch import Tensor

from neurde.fields import Fields
from neurde.forcing.energy_population import energy_population_source
from neurde.forcing.merge import merge_continuum_sources
from neurde.solver.finite_volume.forcing.context import ForceBuildContext
from neurde.solver.finite_volume.forcing.sources.momentum import (
    momentum_acceleration,
    momentum_population_source,
    stress_population_source,
)
from neurde.solver.finite_volume.forcing.time import (
    average_optional,
    capture_corrector_backup,
    euler_predict_velocity,
    midpoint_velocity,
    store_corrector_n_pack,
)
from neurde.solver.finite_volume.physics.compressible_fluids import (
    ENERGY_POPULATION_FACTOR,
)
from neurde.solver.finite_volume.step.step_scratch import StepScratch

if TYPE_CHECKING:
    from neurde.solver.finite_volume.continuum_ibm_manager import (
        FiniteVolumeContinuumIBMManager,
    )
    from neurde.solver.finite_volume.solver import FiniteVolumeSolver


@dataclass(frozen=True)
class PopulationSourcePack:
    """
    The population sources of one evaluation of the continuum sources.

    Args:
        sf: The source of the ``f`` populations, ``(B, Q, *spatial)``. ``None`` without a
            momentum source.
        sg: The source of the ``g`` populations. ``None`` without an energy source.
        acceleration: The acceleration ``F / rho``, ``(B, D, *spatial)``. ``None``
            without a momentum source.
        energy: The energy source density, ``(B, 1, *spatial)``. ``None`` without an
            energy source.
        merged: The merged continuum sources by channel key.
        response: The acceleration response of the physics' own source, when it follows
            the velocity.
        reference_velocity: The velocity at which that source was staged.
        zeroth: The rates of the moments that are the plain sum of a population, by name.
    """

    sf: Tensor | None
    sg: Tensor | None
    acceleration: Tensor | None
    energy: Tensor | None
    merged: dict[str, Tensor]
    response: Tensor | None = None
    reference_velocity: Tensor | None = None
    zeroth: Mapping[str, Tensor] = field(default_factory=dict)


def _ibm_source_dict(
    manager: FiniteVolumeContinuumIBMManager,
    fields: Fields,
    *,
    dt: float,
    solver: FiniteVolumeSolver,
) -> dict[str, Tensor]:
    kinetics = solver.kinetics
    include_energy = any(
        b.ibm.thermal
        in ("t_passive", "isothermal", "hybrid_neumann", "hybrid_dirichlet")
        for b in manager.obstacles
    )
    force, energy = manager.assemble_sources(
        fields,
        Cv=kinetics.Cv if kinetics.populations.has_gas_energy else None,
        include_energy=include_energy,
        step_dt=dt,
    )
    out: dict[str, Tensor] = {}
    if force is not None:
        out["momentum"] = force
    if energy is not None:
        out["energy"] = energy
    return out


def sources_dict_to_momentum_energy(
    sources: Mapping[str, Tensor],
) -> tuple[Tensor | None, Tensor | None]:
    """
    Pick the momentum and energy channels that a DUGKS step applies.

    Args:
        sources: The continuum sources by channel key.

    Returns:
        The momentum and the energy channel. Each is ``None`` where it is absent.
    """
    return sources.get("momentum"), sources.get("energy")


def mechanical_forcing_dict(
    solver: FiniteVolumeSolver,
    fields: Fields,
    *,
    dt: float,
    commit_state: bool,
    observables: Mapping[str, Tensor] | None,
) -> dict[str, Tensor]:
    """
    Evaluate the continuum sources of the forcing law.

    Args:
        solver: The finite-volume solver. It must have a ``forcing_term``.
        fields: The cell carrier.
        dt: The step.
        commit_state: Whether a stateful law advances its own carry.
        observables: The field map to evaluate at. ``None`` selects ``fields.observables``.

    Returns:
        The law's sources by channel key.
    """
    forcing_term = solver.forcing_term
    assert forcing_term is not None
    obs = solver.stated_observables(
        fields.observables if observables is None else observables
    )
    step = obs.get("time_index", 0)
    return forcing_term.sources(obs, dt=dt, step=step, commit=commit_state)


def assemble_merged_grid_sources(
    solver: FiniteVolumeSolver,
    fields: Fields,
    *,
    dt: float,
    commit_forcing_state: bool = True,
    observables: Mapping[str, Tensor] | None = None,
) -> dict[str, Tensor]:
    """
    Merge the IBM, the physics' own and the ``forcing_term`` continuum sources.

    Args:
        solver: The finite-volume solver.
        fields: The cell carrier.
        dt: The step.
        commit_forcing_state: Whether a stateful law advances its own carry. ``False``
            evaluates the law without advancing it.
        observables: The field map for the force evaluation, in place of the live one.
            The midpoint and trapezoid predictors pass one. ``None`` selects the live map.

    Returns:
        The merged continuum sources by channel key.
    """
    parts: list[dict[str, Tensor]] = []
    probe = fields
    if observables is not None:
        probe = Fields.ephemeral(
            observables=dict(observables),
            dists=fields.dists,
            mesoscopic=fields.mesoscopic,
        )
    manager = solver.obstacles.immersed
    if manager is not None and manager.obstacles:
        parts.append(_ibm_source_dict(manager, probe, dt=dt, solver=solver))
    physical = solver.physical_source(probe.observables)
    if not physical.empty:
        # The force the plane has at the state staged: ``F_0 + rho K u``.
        observables = probe.observables
        own = physical.at_state(
            observables[solver.kinetics.populations.mass_observable],
            observables["velocity"],
        ).force
        if own is not None:
            parts.append({"momentum": own})
    forcing_term = solver.forcing_term
    if forcing_term is not None:
        parts.append(
            mechanical_forcing_dict(
                solver,
                fields,
                dt=dt,
                commit_state=commit_forcing_state,
                observables=observables,
            )
        )
    return merge_continuum_sources(*parts)


def clear_active_grid_sources(solver: FiniteVolumeSolver) -> None:
    """
    Clear the grid sources that the step staged on the scratch.

    Args:
        solver: The finite-volume solver.
    """
    scratch = solver.work.require_scratch()
    scratch.grid_sf = None
    scratch.grid_sg = None
    scratch.grid_energy_source = None
    scratch.grid_acceleration = None
    scratch.grid_response = None
    scratch.grid_reference_velocity = None
    scratch.grid_zeroth = None
    scratch.grid_added_time = None
    scratch.grid_source_dt = None


def clear_grid_source_scratch(solver: FiniteVolumeSolver) -> None:
    """
    Clear the staged grid sources and the trapezoid corrector samples.

    Args:
        solver: The finite-volume solver.
    """
    clear_active_grid_sources(solver)
    scratch = solver.work.require_scratch()
    scratch.force_sf_n = None
    scratch.force_sg_n = None
    scratch.force_acceleration_n = None
    scratch.force_energy_n = None
    scratch.force_corrector_pending = False


def build_population_pack(
    solver: FiniteVolumeSolver,
    fields: Fields,
    merged: dict[str, Tensor],
    *,
    ctx: ForceBuildContext,
    tau: Tensor | None,
) -> PopulationSourcePack:
    """
    Build the population sources of *merged* at the state that *fields* holds.

    Args:
        solver: The finite-volume solver.
        fields: The cell carrier.
        merged: The merged continuum sources by channel key.
        ctx: The context of the evaluation.
        tau: The viscous time of the cells
            (:meth:`~neurde.solver.finite_volume.collision.collision.FiniteVolumeCollision.cell_viscous_time`).
            The viscous stress of a momentum source is built from it. ``None`` without
            one, which a momentum source does not allow.

    Returns:
        The population sources.

    Raises:
        NotImplementedError: If the physics has sources of other moments and the centering
            is not ``explicit``. Those sources are staged at the cells at the start of the
            step.
        ValueError: If there is an energy source and the lattice of ``g`` has no static
            weights.
    """
    momentum, energy = sources_dict_to_momentum_energy(merged)
    physical = solver.physical_source(fields.observables)
    zeroth = dict(physical.zeroth)
    if zeroth and ctx.centering != "explicit":
        raise NotImplementedError(
            "the physics' sources of other moments are staged at the cells, at the start "
            f"of the step: force_centering: {ctx.centering} stages the momentum and "
            "energy sources alone"
        )
    sf = None
    acceleration = None
    sg = None
    if momentum is not None:
        observables = fields.observables
        density = observables[solver.kinetics.populations.mass_observable]
        temperature = observables["temperature"]
        f_label = solver.physics.populations.mass_label
        feq = solver.kinetics.equilibrium_populations(observables)[f_label]
        acceleration = momentum_acceleration(momentum, density)
        sf = momentum_population_source(
            peculiar=solver.kinetics.relative_velocities(
                observables["velocity"], temperature
            ),
            acceleration=acceleration,
            feq=feq,
            temperature=temperature,
            r_specific=solver.kinetics.gas_constant,
        )
        assert tau is not None
        sf = sf + stress_population_source(
            lattice=ctx.lattice_f,
            f=fields.dists[f_label],
            feq=feq,
            acceleration=acceleration,
            temperature=temperature,
            tau=tau,
            dt=ctx.dt,
        )
    response = None
    reference_velocity = None
    if ctx.centering == "explicit" and momentum is not None:
        if physical.response is not None:
            response = physical.response
        if solver.implicit_forcing:
            drag = solver.law_response(fields.observables)
            if drag is not None:
                response = drag if response is None else response + drag
        if response is not None:
            reference_velocity = fields.observables["velocity"].clone()
    if energy is not None:
        weights_g = ctx.lattice_g.static_weights
        if weights_g is None:
            raise ValueError(
                "finite-volume solver energy population source requires lattice static_weights"
            )
        sg = energy_population_source(energy, weights_g, alpha=ENERGY_POPULATION_FACTOR)
    return PopulationSourcePack(
        sf=sf,
        sg=sg,
        acceleration=acceleration,
        energy=energy,
        merged=merged,
        response=response,
        reference_velocity=reference_velocity,
        zeroth=zeroth,
    )


def write_population_pack(
    solver: FiniteVolumeSolver,
    pack: PopulationSourcePack,
    *,
    dt: float,
) -> bool:
    """
    Write the population sources of *pack* to the step scratch.

    The function clears the sources that the scratch held before.

    Args:
        solver: The finite-volume solver.
        pack: The population sources.
        dt: The step that the sources were staged for.

    Returns:
        Whether *pack* held any source to write.
    """
    clear_active_grid_sources(solver)
    scratch = solver.work.require_scratch()
    applied = False
    if pack.sf is not None:
        scratch.grid_sf = pack.sf
        scratch.grid_acceleration = pack.acceleration
        scratch.grid_response = pack.response
        scratch.grid_reference_velocity = pack.reference_velocity
        scratch.grid_source_dt = float(dt)
        applied = True
    if pack.sg is not None:
        scratch.grid_sg = pack.sg
        scratch.grid_energy_source = pack.energy
        scratch.grid_source_dt = float(dt)
        applied = True
    if pack.zeroth:
        scratch.grid_zeroth = pack.zeroth
        scratch.grid_source_dt = float(dt)
        applied = True
    return applied


def average_packs(
    pack_n: PopulationSourcePack,
    pack_p: PopulationSourcePack,
) -> PopulationSourcePack:
    """
    Average two packs of population sources.

    The average keeps ``merged`` of *pack_n*. It carries no response, reference velocity
    or zeroth rate.

    Args:
        pack_n: The sources at the start of the step.
        pack_p: The sources at the predicted state.

    Returns:
        The average pack.
    """
    return PopulationSourcePack(
        sf=average_optional(pack_n.sf, pack_p.sf),
        sg=average_optional(pack_n.sg, pack_p.sg),
        acceleration=average_optional(pack_n.acceleration, pack_p.acceleration),
        energy=average_optional(pack_n.energy, pack_p.energy),
        merged=pack_n.merged,
    )


def _observables_with_velocity(
    fields: Fields,
    velocity: Tensor,
) -> dict[str, Tensor]:
    obs = dict(fields.observables)
    obs["velocity"] = velocity
    return obs


def stage_with_centering(
    solver: FiniteVolumeSolver,
    fields: Fields,
    merged_n: dict[str, Tensor],
    *,
    ctx: ForceBuildContext,
) -> bool:
    """
    Stage the population sources of the step under the time centering of the context.

    Args:
        solver: The finite-volume solver.
        fields: The cell carrier at the start of the step.
        merged_n: The merged continuum sources at the start of the step.
        ctx: The context of the evaluation. Its ``centering`` selects the staging.

    Returns:
        Whether the step staged any source.
    """
    centering = ctx.centering
    dt = ctx.dt
    momentum_n, _ = sources_dict_to_momentum_energy(merged_n)
    # every pack below is built at the state *fields* holds, so its viscous time is one,
    # and so is the closures' share of it, which the collide of the step takes from here
    added = None
    tau = None
    if momentum_n is not None:
        added = solver.collision.added_time(fields, dt)
        tau = solver.collision.cell_viscous_time(fields, dt, added)

    def staged(pack: PopulationSourcePack) -> bool:
        applied = write_population_pack(solver, pack, dt=dt)
        if applied:
            solver.work.require_scratch().grid_added_time = added
        return applied

    if centering == "trapezoid_corrector":
        capture_corrector_backup(solver, fields)
        pack = build_population_pack(solver, fields, merged_n, ctx=ctx, tau=tau)
        store_corrector_n_pack(solver, pack)
        return staged(pack)

    if centering in ("explicit", "characteristic") or momentum_n is None:
        return staged(build_population_pack(solver, fields, merged_n, ctx=ctx, tau=tau))

    density = fields.observables[solver.kinetics.populations.mass_observable]
    velocity_n = fields.observables["velocity"]

    if centering == "midpoint":
        u_mid = midpoint_velocity(velocity_n, momentum_n, density, dt=dt)
        merged_mid = assemble_merged_grid_sources(
            solver,
            fields,
            dt=dt,
            commit_forcing_state=False,
            observables=_observables_with_velocity(fields, u_mid),
        )
        return staged(
            build_population_pack(solver, fields, merged_mid, ctx=ctx, tau=tau)
        )

    pack_n = build_population_pack(solver, fields, merged_n, ctx=ctx, tau=tau)
    u_pred = euler_predict_velocity(velocity_n, momentum_n, density, dt=dt)
    merged_p = assemble_merged_grid_sources(
        solver,
        fields,
        dt=dt,
        commit_forcing_state=False,
        observables=_observables_with_velocity(fields, u_pred),
    )
    pack_p = build_population_pack(solver, fields, merged_p, ctx=ctx, tau=tau)
    return staged(average_packs(pack_n, pack_p))


def finish_trapezoid_corrector(solver: FiniteVolumeSolver, fields: Fields) -> None:
    """
    Average ``S`` after the predictor finalize, restore ``t^n`` and stage the average.

    The function leaves ``grid_sf`` and ``grid_sg`` ready for a second collide and advect,
    with no new pre-step staging. It does nothing when no corrector is pending.

    Args:
        solver: The finite-volume solver.
        fields: The cell carrier after the predictor pass.

    Raises:
        RuntimeError: If the pre-step staging did not capture the corrector backup.
    """
    scratch = solver.work.scratch
    if not isinstance(scratch, StepScratch) or not scratch.force_corrector_pending:
        return

    dt = float(solver.work.require_dt())
    merged_p = assemble_merged_grid_sources(
        solver, fields, dt=dt, commit_forcing_state=False
    )
    if not merged_p:
        scratch.clear_corrector_samples()
        return

    pack_n = PopulationSourcePack(
        sf=scratch.force_sf_n,
        sg=scratch.force_sg_n,
        acceleration=scratch.force_acceleration_n,
        energy=scratch.force_energy_n,
        merged={},
    )
    pack_p = build_population_pack(
        solver,
        fields,
        merged_p,
        ctx=solver.force_applicator.build_context(dt=dt),
        tau=solver.collision.cell_viscous_time(fields, dt),
    )
    pack = average_packs(pack_n, pack_p)
    scratch.clear_corrector_samples()

    backup = solver.force_corrector_backup
    if backup is None:
        raise RuntimeError(
            "trapezoid_corrector missing TrialBackup; "
            "capture_corrector_backup must run in pre-step staging."
        )
    solver.step_policy.restore_backup(backup, fields=fields)
    solver.force_corrector_backup = None

    scratch.clear_collide()
    scratch.advected = None
    scratch.old_velocity = None
    scratch.old_temperature = None

    write_population_pack(solver, pack, dt=dt)


__all__ = [
    "PopulationSourcePack",
    "assemble_merged_grid_sources",
    "average_packs",
    "build_population_pack",
    "clear_active_grid_sources",
    "clear_grid_source_scratch",
    "finish_trapezoid_corrector",
    "mechanical_forcing_dict",
    "sources_dict_to_momentum_energy",
    "stage_with_centering",
    "write_population_pack",
]

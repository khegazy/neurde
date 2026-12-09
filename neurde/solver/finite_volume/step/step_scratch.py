# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The typed scratch of one finite-volume trial, from the collide to the finalize.

The collide stages the collided and the bar-plus populations and the old frame. The advect
stages the advected populations. The observables finalize consumes them. Each population state is
a mapping keyed by population label, from the physics' population model, so a step advances
as many populations as the model declares. The class docstring gives each state in the
symbols of the paper.

It is a separate file because the forcing staging, the DUGKS face pass, the observer and
the step work all import ``StepScratch``. The scratch lives on ``FiniteVolumeSolver.work``, which
is the solver's own bookkeeping, and not in the typed ``mesoscopic`` partition. The step
produces populations and observables, and the scratch is the scaffolding that it used.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import torch

Tensor = torch.Tensor


@dataclass
class StepScratch:
    """
    The ephemeral staging of one finite-volume trial step.

    The recorder does not write it to HDF5.

    Args:
        collided: The tilde populations by label after the collision half of
            [@Kallikounis2022, Eqs. 42-43],
            ``(2 tau - dt) / (2 tau + dt) tilde + 2 dt / (2 tau + dt) eq``, before the flux
            divergence.
        prepared: What the transport built from the collide, by label. For the DUGKS
            transport these are the bar-plus populations of
            [@Kallikounis2022, Eq. 46], which the face fluxes are built from. Empty for a transport that needs nothing.
        old_velocity: The velocity of the old frame, the observable of ``t^n`` that the
            populations of the cells are expressed in until the reframe.
        old_temperature: The temperature of the old frame.
        advected: The tilde populations of ``t^{n+1}`` by label after the flux divergence
            ([@Kallikounis2022, Eqs. 42-43 and 52]). They are still in the old frame,
            before the reframe.
        grid_sf: The staged source of the ``f`` populations.
        grid_sg: The staged source of the ``g`` populations.
        grid_energy_source: The staged energy source density.
        grid_acceleration: The staged acceleration.
        grid_source_dt: The step that the grid sources were staged for.
        grid_response: The acceleration response of the physics' own source, when it
            follows the velocity, as the rotation of a plane does.
        grid_reference_velocity: The velocity at which that source was staged. The
            recovered velocity is solved from it.
        grid_zeroth: The rates of the zeroth moments that the physics carries beyond
            momentum and energy, such as the cleaning scalar, by name. Staged at the start
            of the step.
        grid_added_time: The viscous time that the closures add to the cells at the start
            of the step, when staging the viscous stress of a force read it. The collide
            takes it and does not read the closures of the same state again.
        force_sf_n: The ``S^n`` of the ``f`` populations from the predictor pass.
        force_sg_n: The ``S^n`` of the ``g`` populations from the predictor pass.
        force_acceleration_n: The acceleration of the predictor pass.
        force_energy_n: The energy source density of the predictor pass.
        force_corrector_pending: Whether the trapezoid corrector still has to run.
    """

    collided: Mapping[str, Tensor] | None = None
    prepared: Mapping[str, Tensor] | None = None
    old_velocity: Tensor | None = None
    old_temperature: Tensor | None = None
    advected: Mapping[str, Tensor] | None = None
    grid_sf: Tensor | None = None
    grid_sg: Tensor | None = None
    grid_energy_source: Tensor | None = None
    grid_acceleration: Tensor | None = None
    grid_source_dt: float | None = None
    grid_response: Tensor | None = None
    grid_reference_velocity: Tensor | None = None
    grid_zeroth: Mapping[str, Tensor] | None = None
    grid_added_time: Tensor | None = None
    # Trapezoid trial-corrector: the predictor collide and advect pass keeps S^n, so
    # that the second pass can stage (S^n + S^{n+1})/2.
    force_sf_n: Tensor | None = None
    force_sg_n: Tensor | None = None
    force_acceleration_n: Tensor | None = None
    force_energy_n: Tensor | None = None
    force_corrector_pending: bool = False

    @property
    def has_advected(self) -> bool:
        """Whether the advected populations are staged."""
        return self.advected is not None

    def clear_collide(self) -> None:
        """Drop the collided and the prepared populations."""
        self.collided = None
        self.prepared = None

    def require_collide(self) -> tuple[Mapping[str, Tensor], Mapping[str, Tensor]]:
        """
        Return the collided and the prepared populations that the collide staged.

        Returns:
            The ``collided`` and the ``prepared`` populations, by label.

        Raises:
            KeyError: If the collide has not staged both.
        """
        if self.collided is None or self.prepared is None:
            raise KeyError("collide scratch is incomplete on StepScratch")
        return self.collided, self.prepared

    def clear_corrector_samples(self) -> None:
        """Drop the predictor pass's retained ``S^n`` once the corrector has used it."""
        self.force_sf_n = None
        self.force_sg_n = None
        self.force_acceleration_n = None
        self.force_energy_n = None
        self.force_corrector_pending = False

    def take_advected(self) -> Mapping[str, Tensor]:
        """
        Remove the advected populations from the scratch and return them.

        Returns:
            The advected populations, by label.

        Raises:
            KeyError: If the advect has not staged them.
        """
        advected = self.advected
        if advected is None:
            raise KeyError("advected scratch missing on StepScratch")
        self.advected = None
        return advected

    def is_empty(self) -> bool:
        """
        Tell whether every field of the scratch is unset.

        Returns:
            ``True`` when nothing is staged and no corrector is pending.
        """
        return (
            self.collided is None
            and self.prepared is None
            and self.old_velocity is None
            and self.old_temperature is None
            and not self.has_advected
            and self.grid_sf is None
            and self.grid_sg is None
            and self.grid_energy_source is None
            and self.grid_acceleration is None
            and self.grid_source_dt is None
            and self.grid_response is None
            and self.grid_reference_velocity is None
            and self.grid_zeroth is None
            and self.grid_added_time is None
            and self.force_sf_n is None
            and self.force_sg_n is None
            and self.force_acceleration_n is None
            and self.force_energy_n is None
            and not self.force_corrector_pending
        )


__all__ = ["StepScratch"]

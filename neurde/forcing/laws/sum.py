# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The ``sum`` forcing law: several forcing laws that act together as one.

The module registers the law under the type ``sum``. One law to a file is the convention
of ``forcing/laws/``. The law builds its terms through ``forcing_law_class`` and merges
their sources with ``merge_continuum_sources``.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, override

import torch

from neurde.config.components.forcing import SumForcingTermConfig
from neurde.forcing import forcing_law_class
from neurde.forcing.law import ForcingLaw, ForcingState
from neurde.forcing.merge import merge_continuum_sources
from neurde.forcing.registry import register_forcing

if TYPE_CHECKING:
    from neurde.context.context import NeurdeContext
    from neurde.physics_schemes.base.physics import BasePhysics


@register_forcing("sum")
class SumForcing(ForcingLaw[SumForcingTermConfig]):
    """
    The laws of ``forcing_term: {type: sum, terms: [...]}``, presented as one law.

    Sources add term by term. So do the responses ``K = d(F / rho) / du``, because the
    slope of a sum is the sum of the slopes. The half step of the LBM then reads the
    total as it reads one law. The law holds what each stateful term carries, one entry
    for each term. A refused trial, a checkpoint and a resume then treat the sum as they
    treat a term.

    A class states some facts before any law is built: its channels, and whether a
    finite-volume step can apply it explicitly. A reader takes them from the classes of
    the terms (:func:`~neurde.forcing.forcing_law_classes`) and not from this class.

    Args:
        context: The context of the run.
        physics: The physics of the run.
        config: The ``sum`` config. Its ``terms`` list the configs of the laws to add.

    Attributes:
        terms: The laws of the terms, in the order of the config.
        stateful: Whether any term is stateful.
    """

    def __init__(
        self,
        context: NeurdeContext,
        physics: BasePhysics[Any],
        config: SumForcingTermConfig,
    ) -> None:
        super().__init__(context, physics, config)
        self.terms = torch.nn.ModuleList(
            forcing_law_class(term.type)(context, physics, term)
            for term in config.terms
        )
        self.stateful = any(term.stateful for term in self.laws)

    @property
    def laws(self) -> list[ForcingLaw]:
        """The terms, in the order that the case states them."""
        return [term for term in self.terms if isinstance(term, ForcingLaw)]

    @property
    def nonlinear_response(self) -> bool:
        """Whether any term has a nonlinear response."""
        return any(law.nonlinear_response for law in self.laws)

    def set_driven(
        self,
        param: str,
        value: float,
        *,
        source: str | None = None,
        axis: str | None = None,
    ) -> None:
        """
        Drive the one term that has the knob ``param``.

        Args:
            param: The name of the knob. Exactly one term must declare it in
                ``driven_params``.
            value: The new value of the knob.
            source: The ``control_id`` of a source, passed to the term.
            axis: The axis name of a position component, passed to the term.

        Raises:
            ValueError: If the number of terms that declare ``param`` is not one.
        """
        owners = [law for law in self.laws if param in law.driven_params]
        if len(owners) != 1:
            declared = sorted(
                frozenset().union(*(law.driven_params for law in self.laws))
            )
            raise ValueError(
                f"the sum has {len(owners)} terms with a driven parameter {param!r}, and "
                f"a binding names exactly one; the terms declare {declared}"
            )
        owners[0].set_driven(param, value, source=source, axis=axis)
        self.steered = True

    def spatial_update(self) -> None:
        """Refresh the derived buffers of every term."""
        for law in self.laws:
            law.spatial_update()

    @override
    def reads_step(self) -> bool:
        return any(law.reads_step() for law in self.laws)

    def validate_time_step(self, dt: float | torch.Tensor) -> None:
        """
        Reject a step size that a term cannot integrate stably.

        Each term raises if it rejects ``dt``.

        Args:
            dt: The step size, in the active solver time.
        """
        for law in self.laws:
            law.validate_time_step(dt)

    def enter_lattice_frame(self, table: Any) -> None:  # noqa: ANN401
        """
        Move the scalars of every term into lattice units.

        Args:
            table: The unit table of the run.
        """
        for law in self.laws:
            law.enter_lattice_frame(table)

    def restore_physical_carries(self) -> None:
        """Restore the physical baselines of every term."""
        for law in self.laws:
            law.restore_physical_carries()

    def load_checkpoint_state(self, raw: Mapping[str, Any]) -> None:
        """
        Restore the carry of each term.

        Each term checks the carry that it is handed as it does when it stands alone.

        Args:
            raw: The checkpoint mapping. Its ``carry`` entry holds one state for each
                term under ``terms``. A term with no state has ``None``. A missing
                entry means no carry.
        """
        carry = raw.get("carry")
        if carry is None:
            self.carry = None
            return
        states = carry["terms"]
        restored: list[ForcingState | None] = []
        for law, state in zip(self.laws, states):
            if state is None:
                restored.append(None)
                continue
            law.load_checkpoint_state({"carry": state})
            restored.append(law.carry)
            law.carry = None
        self.carry = {"terms": restored}

    def calculate_sources(
        self,
        observables: Mapping[str, torch.Tensor],
        *,
        dt: float | torch.Tensor,
        step: int | torch.Tensor,
        state: ForcingState | None,
    ) -> tuple[dict[str, torch.Tensor], ForcingState | None]:
        """
        Return the sum of the sources of the terms.

        Args:
            observables: The observables of the state by name.
            dt: The step size, in the active solver time.
            step: The index of the accepted step.
            state: The carry of the previous step, with one entry for each term under
                ``terms``, or ``None``.

        Returns:
            The merged sources, and the carry that the step proposes. The carry is
            ``None`` when no term has one.
        """
        laws = self.laws
        states = [None] * len(laws) if state is None else state["terms"]
        results = [
            law.calculate_sources(observables, dt=dt, step=step, state=carried)
            for law, carried in zip(laws, states)
        ]
        merged = merge_continuum_sources(*(sources for sources, _ in results))
        if all(carried is None for _, carried in results):
            return merged, None
        return merged, {"terms": [carried for _, carried in results]}

    def acceleration_response(
        self, observables: Mapping[str, torch.Tensor]
    ) -> torch.Tensor | None:
        """
        Return the sum of the responses of the terms that have one.

        Args:
            observables: The observables of the state by name.

        Returns:
            The summed response, of shape ``(B, D, D, *spatial)``, or ``None`` when no
            term has a response.
        """
        responses = [
            response
            for law in self.laws
            if (response := law.acceleration_response(observables)) is not None
        ]
        return sum(responses[1:], start=responses[0]) if responses else None


__all__ = ["SumForcing"]

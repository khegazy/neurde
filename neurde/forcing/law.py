# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The base class of the continuum source laws, and the carry of a stateful law.

``ForcingLaw`` is what a solver asks for sources, and ``ForcingState`` is what a
stateful law passes from step to step. The LBM, the finite-volume solver and tests build a law
from the context and the physics of the run, so this file imports no solver class. The
modules of ``laws/`` subclass it, and the registry imports it.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from neurde.units.table import Units

import abc
from collections.abc import Callable, Mapping
from typing import Any, ClassVar, Generic, Literal

import torch
from typing_extensions import TypeVar

from neurde.config.components.forcing import ForcingTermConfigBase
from neurde.context.context import NeurdeContext
from neurde.context.numeric import Numeric
from neurde.physics_schemes.base.moment_source import MomentSource
from neurde.physics_schemes.base.physics import BasePhysics
from neurde.runtime.distributed.domain import owned_cell_slices as dd_owned_cell_slices
from neurde.runtime.distributed.halo import sum_across_ranks as dd_sum_across_ranks

ForcingState = dict[str, Any]
"""
What a stateful law carries from step to step.

Only ``random_modes`` has any. Its ``coefficients`` and ``step`` tensors and the
``settings`` that identify the run belong to it, so that a resume refuses a carry from
another run. A ``sum`` law nests the carry of each term under ``terms``.
"""


ConfigT = TypeVar("ConfigT", bound=ForcingTermConfigBase, default=ForcingTermConfigBase)


class ForcingLaw(torch.nn.Module, abc.ABC, Generic[ConfigT]):
    """
    A continuum source law of a run.

    The LBM, the finite-volume solver and tests build a law from a ``forcing_term`` config. Each
    law narrows ``ConfigT`` to its own config class.

    ``calculate_sources`` returns a dict of named channels, the right-hand sides of the
    continuum equations. The canonical keys are ``mass`` (the continuity right-hand
    side, the acoustic monopole ``q``), ``momentum``, ``energy`` (the full right-hand
    side of the energy equation, with the ``u·F`` work of a force) and
    ``momentum_flux`` (the stress or quadrupole field whose divergence enters the
    momentum equation). An application declares an allow-list and rejects other
    names.

    ``sources["momentum"]`` is the conservative force in
    ``d(carrier * velocity) / dt = ... + force``. The carrier is the momentum observable of
    the physics: ``density``, or ``height`` for shallow water. The solver-specific
    application of a source lives outside this module. Examples are the Guo kernel, the
    acoustic multipole Guo kernel and the finite-volume discrete source.

    Args:
        context: The context of the run. The law reads its grid, layout and numeric.
        physics: The physics of the run. A law reads the viscosity or the source
            capability from it.
        config: The ``forcing_term`` config of this law's type.

    Raises:
        ValueError: If ``context`` has no recorded observables. The first of them is the
            momentum carrier.

    Attributes:
        stateful: Whether the law carries state from step to step. Only ``random_modes``
            and a ``sum`` that holds it set it.
        channels: The continuum channels that ``calculate_sources`` returns. A solver
            reads it before it builds, to refuse a law whose channels it has no equation
            for.
        preserves_translation: Whether the law is the same at every place. A localized
            source is not.
        preserves_isotropy: Whether the law is the same along every axis and under
            mirrors. A body force along one axis is not. Training-time geometric
            augmentation asks a forced case for both properties.
        lbm_source_application: How the LBM applies the sources. ``body_force`` is one
            ``momentum`` channel with the Guo kernel. ``multipole`` is the ``mass``,
            ``momentum`` and ``momentum_flux`` channels, with the Xiao mass and force
            terms and the source-corrected observables of the physics. ``None`` is a law that
            the LBM has no application for, such as an energy source, and the LBM
            refuses it when it builds.
        implicit_stepping: Whether the law follows the velocity stiffly, as a drag of
            the order of one step does. A finite-volume step then solves its half
            step through :meth:`acceleration_response`, as the LBM does, and does not
            apply the force at the state that the step began from. Such a law works only
            with the explicit centering (``force_centering: explicit``).
        config: The config of the law.
        context: The context of the run.
        physics: The physics of the run.
        momentum_carrier_name: The name of the momentum carrier in the observables.
        carry: What a stateful law needs to continue its own trajectory, or ``None``.
            The Ornstein-Uhlenbeck random-mode law advances coefficients from one step
            to the next, and a resume that lost them would carry no forcing at all. The
            law holds it as a member and not as a slot on the carrier, because nothing
            outside the law reads it and it needs no unit. ``calculate_sources`` runs
            inside the unit frame of the solver, so the law creates and consumes the carry in
            one unit system.
        steered: Whether runtime control has driven a knob. The sources then move
            between steps.
        driven_params: The knobs of this law that a runtime-control track can drive. It
            is a class attribute, so that :meth:`set_driven` raises for a binding to a
            knob that the law does not have.
    """

    stateful: bool = False
    channels: ClassVar[frozenset[str]] = frozenset({"momentum"})
    preserves_translation: ClassVar[bool] = True
    preserves_isotropy: ClassVar[bool] = True
    lbm_source_application: ClassVar[Literal["body_force", "multipole"] | None] = (
        "body_force"
    )
    implicit_stepping: ClassVar[bool] = False
    config: ConfigT
    context: NeurdeContext
    physics: BasePhysics[Any]
    momentum_carrier_name: str

    carry: ForcingState | None

    steered: bool

    driven_params: ClassVar[frozenset[str]] = frozenset()

    def set_driven(
        self,
        param: str,
        value: float,
        *,
        source: str | None = None,
        axis: str | None = None,
    ) -> None:
        """
        Drive one knob to a value, in the frame of this law.

        The value arrives inside the unit bracket of the solver, so it is already in the units
        that the law computes in. The method fills a tensor attribute of the name
        ``param`` in place and replaces a float attribute. Any other attribute is an
        error. A law with sources (:class:`MultipoleSourcesLaw`) takes ``source`` and
        ``axis`` as well. Every other law drives its own knobs only.

        Args:
            param: The name of the knob. It must be in ``driven_params``.
            value: The new value of the knob.
            source: The ``control_id`` of a source, for a law that has sources. ``None``
                for any other law.
            axis: The axis name of a position component, for a law that has sources.
                ``None`` for any other law.

        Raises:
            ValueError: If ``source`` or ``axis`` is given, or if ``param`` is not in
                ``driven_params``.
            TypeError: If the attribute ``param`` is neither a tensor nor a float.
        """
        if source is not None or axis is not None:
            raise ValueError(
                f"{type(self).__name__} has no sources to drive "
                f"(source={source!r}, axis={axis!r})"
            )
        if param not in self.driven_params:
            raise ValueError(
                f"{type(self).__name__} has no driven parameter {param!r}; "
                f"it declares {sorted(self.driven_params)}"
            )
        current = getattr(self, param)
        if isinstance(current, torch.Tensor):
            current.fill_(float(value))
        elif isinstance(current, float):
            setattr(self, param, float(value))
        else:
            raise TypeError(
                f"{type(self).__name__}.{param} is a {type(current).__name__}, so a "
                "track cannot drive it; a driven knob is a tensor or a float"
            )
        self.steered = True

    def __init__(
        self, context: NeurdeContext, physics: BasePhysics[Any], config: ConfigT
    ) -> None:
        super().__init__()
        self.carry = None
        self.steered = False
        self.context = context
        self.physics = physics
        self.config = config
        core = context.core_observables
        if not core:
            raise ValueError(
                f"{context.physics_cls.__name__} has no recorded observables; "
                "forcing needs a momentum carrier observable."
            )
        object.__setattr__(self, "momentum_carrier_name", str(core[0]))

    @property
    def numeric(self) -> Numeric:
        """The device, precision and guards of the run."""
        return self.context.numeric

    @property
    def owned_cell_slices(self) -> tuple[slice, ...]:
        """The slices of the cells that this rank owns on its field, without halos."""
        return dd_owned_cell_slices(
            self.context.layout,
            self.context.grid.D,
        )

    def sum_across_ranks(self, value: torch.Tensor) -> torch.Tensor:
        """
        Sum a tensor over the ranks of a decomposed run.

        Args:
            value: The partial sum of this rank.

        Returns:
            The sum over all ranks. Without a decomposition it is ``value``.
        """
        return dd_sum_across_ranks(value, self.context.layout)

    def momentum_carrier(self, observables: Mapping[str, torch.Tensor]) -> torch.Tensor:
        """
        Read the momentum carrier from the observables.

        Args:
            observables: The observables of the state by name.

        Returns:
            The carrier, of shape ``(B, 1, *spatial)``.

        Raises:
            ValueError: If the carrier is not in ``observables``.
        """
        name = self.momentum_carrier_name
        if name not in observables:
            raise ValueError(
                f"forcing requires momentum carrier {name!r} in observables."
            )
        return observables[name]

    def check_layout(self, carrier: torch.Tensor, velocity: torch.Tensor) -> None:
        """
        Refuse a carrier and a velocity that are not one grid of this law's dimension.

        Args:
            carrier: The momentum carrier, of shape ``(B, 1, *grid)``.
            velocity: The velocity, of shape ``(B, D, *grid)``.

        Raises:
            ValueError: If the two tensors differ in rank, batch size or grid, or have
                the wrong component count.
        """
        dimension = self.context.grid.D
        if (
            carrier.ndim != dimension + 2
            or velocity.ndim != dimension + 2
            or carrier.shape[0] != velocity.shape[0]
            or carrier.shape[1] != 1
            or velocity.shape[1] != dimension
            or carrier.shape[2:] != velocity.shape[2:]
        ):
            raise ValueError("momentum carrier and velocity layouts do not match.")

    def carrier_mean(self, carrier: torch.Tensor, field: torch.Tensor) -> torch.Tensor:
        """
        Average a field over the owned cells of every rank, weighted by the carrier.

        Args:
            carrier: The momentum carrier, of shape ``(B, 1, *grid)``.
            field: The field to average, of shape ``(B, D, *grid)``.

        Returns:
            The mean of each component, of shape ``(B, D, 1, ...)`` with one ``1`` for
            each spatial axis.
        """
        dimension = self.context.grid.D
        owned = (slice(None), slice(None), *self.owned_cell_slices)
        carrier_owned = carrier[owned]
        field_owned = field[owned]
        spatial_axes = tuple(range(2, field.ndim))
        packed = torch.cat(
            (
                (carrier_owned * field_owned).sum(dim=spatial_axes),
                carrier_owned.sum(dim=spatial_axes),
            ),
            dim=1,
        )
        packed = self.sum_across_ranks(packed)
        mean = packed[:, :dimension] / packed[:, -1:]
        return mean.reshape(field.shape[0], dimension, *([1] * dimension))

    def spatial_update(self) -> None:
        """Refresh the buffers that derive from the discretization of the run."""

    def reads_step(self) -> bool:
        """
        Tell whether the sources depend on the step the law is asked at.

        A law that does depends on the step and not only on the state. The samples of a
        batch must then start at the same step.

        Returns:
            ``True`` for such a law. The base class returns ``False``.
        """
        return False

    def validate_time_step(self, dt: float | torch.Tensor) -> None:
        """
        Reject a step size that this law cannot integrate stably.

        The solver calls this method once with its step at construction. A law with no
        step-size constraint accepts every ``dt``. A constant force and a uniform
        heating rate are such laws.

        Args:
            dt: The step size, in the active solver time.
        """
        del dt

    def replace_derived_buffer(self, name: str, value: torch.Tensor) -> None:
        """
        Set a derived buffer, and register it first if the law has none of that name.

        The buffer is not persistent, so a checkpoint leaves it out.

        Args:
            name: The name of the buffer.
            value: The new value.
        """
        if name in self._buffers:
            setattr(self, name, value)
        else:
            self.register_buffer(name, value, persistent=False)

    @abc.abstractmethod
    def calculate_sources(
        self,
        observables: Mapping[str, torch.Tensor],
        *,
        dt: float | torch.Tensor,
        step: int | torch.Tensor,
        state: ForcingState | None,
    ) -> tuple[dict[str, torch.Tensor], ForcingState | None]:
        """
        Return the sources for one attempted solver step.

        Args:
            observables: The observables of the state by name. The law reads the momentum
                carrier from it, and a law that follows the flow reads ``velocity``.
            dt: The step size, in the active solver time. A stateful law uses ``0`` to
                initialize or to read without advancing.
            step: The index of the accepted step.
            state: The carry of the previous step, or ``None`` at the first call.

        Returns:
            The sources by channel key, and the carry that the step proposes. A step
            that the solver rejects discards the proposal.
        """
        raise NotImplementedError

    def sources(
        self,
        observables: Mapping[str, torch.Tensor],
        *,
        dt: float | torch.Tensor,
        step: int | torch.Tensor,
        commit: bool = True,
    ) -> dict[str, torch.Tensor]:
        """
        Return the sources of this step, and advance the carry unless asked not to.

        A predictor pass passes ``commit=False``. The midpoint and trapezoid centerings
        evaluate the law at a trial state. They must not move the trajectory that the
        accepted step continues from.

        Args:
            observables: The observables of the state by name.
            dt: The step size, in the active solver time.
            step: The index of the accepted step.
            commit: Whether the law stores the proposed carry.

        Returns:
            The sources by channel key.
        """
        out, next_state = self.calculate_sources(
            observables, dt=dt, step=step, state=self.carry
        )
        if commit:
            self.carry = next_state
        return out

    def acceleration_response(
        self, observables: Mapping[str, torch.Tensor]
    ) -> torch.Tensor | None:
        """
        Return the rate at which the momentum source follows the velocity.

        The rate is ``K = d(F / rho) / du`` at ``observables``. It is a field of
        ``D x D`` matrices. A drag that is the same along every axis gives a diagonal
        matrix. For a law that is nonlinear in the speed, ``K`` is the slope and not the
        ratio. A source that does not follow the velocity has no response. A constant
        force and a random field are such sources.

        An LBM step that stores half a force in its populations needs this rate. It
        reads the velocity that the half step is taken at, and not the one that the step
        began with. A law that feeds back on the flow, such as a linear drive, has the
        force at the reported velocity, and the half step then solves for it.

        Args:
            observables: The observables of the state by name.

        Returns:
            The response, of shape ``(B, D, D, *spatial)``, or ``None`` for a source
            with no response. The base class returns ``None``.
        """
        del observables
        return None

    @property
    def nonlinear_response(self) -> bool:
        """
        Whether the response moves with the velocity that it is read at.

        A quadratic drag and a learned drag do so. The half step of the LBM then reads
        the law again at the velocity that it finds, until the two agree
        (:func:`~neurde.physics_schemes.base.moment_source.settle_half_step`). The source
        is the trapezoid rule solved and not lagged. A response that is the same at
        every velocity needs one solve. A rotation and a drag that is linear in the
        velocity are such responses.
        """
        return False

    def half_step_source(
        self, observables: Mapping[str, torch.Tensor], *, step: int | torch.Tensor
    ) -> MomentSource:
        """
        Return this law's momentum source as the LBM half step reads it.

        The method evaluates the force where the law stands and does not advance it
        (``dt = 0``, ``commit=False``). The carry of a stateful law is the one that the
        step that just ran left. A law with an :meth:`acceleration_response` splits the
        force as ``F(u) = F0 + rho K u``, so the half step solves for the velocity that
        it is taken at. The velocity in ``observables`` is the best estimate of that
        velocity. At the first read it is the velocity of the populations. Where the
        response is nonlinear (:attr:`nonlinear_response`), it is each later estimate of
        the velocity of the half step.

        Args:
            observables: The observables of the state by name. Its velocity is that of the
                populations before the half step, or the latest estimate.
            step: The index of the accepted step.

        Returns:
            The source. It is empty for a law that the LBM does not step as a momentum
            source. The multipole law and an energy law are such laws. The physics reads
            the sources of the multipole law.
        """
        if self.lbm_source_application != "body_force":
            return MomentSource()
        force = self.sources(observables, dt=0.0, step=step, commit=False)["momentum"]
        response = self.acceleration_response(observables)
        if response is None:
            return MomentSource(force=force)
        follow = self.momentum_carrier(observables) * (
            response * observables["velocity"].unsqueeze(1)
        ).sum(dim=2)
        return MomentSource(
            force=force - follow, response=response, implicit=self.nonlinear_response
        )

    def checkpoint_state(self) -> dict[str, Any] | None:
        """
        Return what a resume needs.

        Returns:
            A dict with the ``carry``, or ``None`` when the law has none.
        """
        return None if self.carry is None else {"carry": self.carry}

    def load_checkpoint_state(self, raw: Mapping[str, Any]) -> None:
        """
        Restore the carry from a checkpoint.

        Args:
            raw: The mapping that ``checkpoint_state`` returned. Its ``carry`` entry is
                the carry. A missing entry means no carry.
        """
        self.carry = raw.get("carry")

    def localize_state(self, fn: Callable[[torch.Tensor], torch.Tensor]) -> None:
        """
        Leave the carry as it is.

        The law builds the carry on the grid of this rank, so there is nothing to slice.

        Args:
            fn: The function that slices a tensor to the brick of this rank. The law
                does not use it.
        """
        del fn

    def reset_state(self) -> None:
        """Drop the carry, so that the next call starts a new trajectory."""
        self.carry = None

    def enter_lattice_frame(self, table: Units) -> None:
        """
        Move the scalars that the law owns into lattice units at the entry to a rollout.

        Args:
            table: The unit table of the run.
        """
        del table

    def restore_physical_carries(self) -> None:
        """Restore the physical baselines before the context leaves solver units."""


__all__ = ["ForcingLaw", "ForcingState"]

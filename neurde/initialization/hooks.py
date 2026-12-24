# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The hooks of a case: how a group paints its initial state and verifies it.

The ``initialize.py`` files of the groups import this file, and it imports the solver
classes only for type checking. It is separate from `loader.py` for that reason.

A group module (``simulations/<group>/initialize.py``) registers what it offers with
decorators, one per case it serves. The loader does not find a function by its name::

    @initializer("subsonic", "transonic", initial_conditions=ShockTubeIC)
    def shock_tube(solver, ctx, ic):
        ...

    @shock_tube.population_corrector      # optional: the non-equilibrium seed
    def shock_tube_fneq(solver, observables, ic):
        ...

    @shock_tube.parameters                # optional: derive physics parameters
    def shock_tube_parameters(ctx):
        ...

The decorator names the case ids that the function serves. It names the
``initial_conditions`` keys that the function reads, as a subclass of
:class:`~neurde.config.components.initial_conditions.InitialConditions`. Without one, the
block can state only the scalars that the library reads. The loader hands the function
the block validated against those keys. Two functions for one case, or a hook for no
case, are errors. The contract test over every case file reports them.

``simulations/<group>/verify.py`` registers its functions in the same way, with
:func:`verifier`.
"""

from __future__ import annotations

import functools
import types
from collections.abc import Callable, Mapping
from typing import TYPE_CHECKING, overload

import torch
from pydantic import ValidationError

from neurde.config.components.initial_conditions import InitialConditions
from neurde.config.project import case_group, load_group_module
from neurde.fields import Fields
from neurde.initialization.context import InitializeContext, InitializeResult

if TYPE_CHECKING:
    from pydantic import BaseModel

    from neurde.physics_schemes.base.parameters import ParametersHookContext
    from neurde.solver.base import KineticSolver
    from neurde.verification.load import (
        VerifyArtifacts,
        VerifyCaseFn,
        VerifyCfg,
        VerifyHookReturn,
    )

type Painted = Fields | InitializeResult
type Paint[IC: InitialConditions] = Callable[
    [KineticSolver, InitializeContext, IC], Painted
]
type Corrector[IC: InitialConditions] = Callable[
    [KineticSolver, Mapping[str, torch.Tensor], IC], Mapping[str, torch.Tensor]
]
type ParametersCalculator = Callable[..., BaseModel | None]


class Initializer[IC: InitialConditions]:
    """
    One function that paints the initial state of one or more cases.

    The constructor raises an error if ``cases`` is empty.

    Args:
        cases: The case ids that the function serves. At least one.
        paint: The function that paints the state. It takes the solver, the context and
            the validated block.
        initial_conditions: The model of the ``initial_conditions`` block that the
            function reads.

    Raises:
        ValueError: If ``cases`` is empty.

    Attributes:
        corrector: The registered population corrector. `None` until one is registered.
        parameters_calculator: The registered derivation of physics parameters. `None`
            until one is registered.
    """

    def __init__(
        self,
        cases: tuple[str, ...],
        paint: Paint[IC],
        initial_conditions: type[IC],
    ) -> None:
        if not cases:
            raise ValueError("an initializer serves at least one case id")
        self.cases = cases
        self.paint = paint
        self.initial_conditions = initial_conditions
        self.corrector: Corrector[IC] | None = None
        self.parameters_calculator: ParametersCalculator | None = None

    def for_cases(self, *cases: str) -> Initializer[IC]:
        """
        Return this initializer again, for other case ids.

        Use it for another group's case that starts from the same state. The new
        initializer keeps the paint function, the model, the corrector and the
        parameters calculator.

        Args:
            *cases: The case ids that the new initializer serves.

        Returns:
            A new initializer for *cases*.
        """
        again = Initializer(cases, self.paint, self.initial_conditions)
        again.corrector = self.corrector
        again.parameters_calculator = self.parameters_calculator
        return again

    def population_corrector(self, corrector: Corrector[IC]) -> Corrector[IC]:
        """
        Register the analytic non-equilibrium seed in place of the consistent one.

        The seed replaces the consistent initialization.

        Args:
            corrector: The function that builds the corrections. It takes the solver,
                the observables and the validated block.

        Returns:
            *corrector*, so that the method works as a decorator.

        Raises:
            ValueError: If the initializer already has a population corrector.
        """
        if self.corrector is not None:
            raise ValueError(f"cases {self.cases} already have a population corrector")
        self.corrector = corrector
        return corrector

    def parameters(self, calculator: ParametersCalculator) -> ParametersCalculator:
        """
        Register the derivation of physics parameters that precedes the build.

        Args:
            calculator: The function that derives the parameters. It takes a
                `ParametersHookContext`.

        Returns:
            *calculator*, so that the method works as a decorator.

        Raises:
            ValueError: If the initializer already has a parameters calculator.
        """
        if self.parameters_calculator is not None:
            raise ValueError(f"cases {self.cases} already have a parameters calculator")
        self.parameters_calculator = calculator
        return calculator

    def validate(self, authored: Mapping[str, object], *, case: str) -> IC:
        """
        Validate the authored block against the model of this initializer.

        Args:
            authored: The ``initial_conditions`` block as the case file states it.
            case: The case id. A validation error names it.

        Returns:
            The block as an instance of the model of this initializer.

        Raises:
            ValueError: If the block does not match the model. The message names the
                case.
        """
        try:
            return self.initial_conditions.model_validate(authored)
        except ValidationError as error:
            if self.initial_conditions is InitialConditions:
                library = sorted(InitialConditions.model_fields)
                unknown = sorted(set(authored) - set(library))
                if unknown:
                    name = getattr(self.paint, "__name__", "of this case")
                    raise ValueError(
                        f"case {case!r}: the initializer {name!r} "
                        "declares no initial_conditions model, so it takes no keys "
                        f"of its own, and the block states {unknown}. The block may "
                        f"state only the library scalars {library}. Remove the keys, "
                        "or declare them as a subclass of InitialConditions with "
                        "initializer(..., initial_conditions=<the subclass>)."
                    ) from error
            raise ValueError(
                f"case {case!r}: initial_conditions do not match "
                f"{self.initial_conditions.__name__}:\n{error}"
            ) from error

    def __call__(
        self, solver: KineticSolver, ctx: InitializeContext
    ) -> InitializeResult:
        """Paint the case of *ctx* and hand the hook its validated block."""
        ic = self.validate(ctx.authored_initial_conditions, case=ctx.case_id)
        painted = self.paint(solver, ctx, ic)
        if isinstance(painted, Fields):
            result = InitializeResult(fields=painted)
        elif isinstance(painted, InitializeResult):
            result = painted
        else:
            raise TypeError(
                f"an initializer returns Fields or InitializeResult, got "
                f"{type(painted).__name__}"
            )
        corrector = result.population_corrector
        if corrector is None and self.corrector is not None:
            seed = self.corrector

            def corrector(
                solver: KineticSolver, observables: Mapping[str, torch.Tensor]
            ) -> Mapping[str, torch.Tensor]:
                return seed(solver, observables, ic)

        return InitializeResult(fields=result.fields, population_corrector=corrector)


@overload
def initializer(
    *cases: str,
) -> Callable[
    [Callable[[KineticSolver, InitializeContext], Painted]],
    Initializer[InitialConditions],
]: ...
@overload
def initializer[IC: InitialConditions](
    *cases: str, initial_conditions: type[IC]
) -> Callable[[Paint[IC]], Initializer[IC]]: ...
def initializer(
    *cases: str, initial_conditions: type[InitialConditions] | None = None
) -> Callable[..., Initializer[InitialConditions]]:
    """
    Register a function as the initial state of the cases it serves.

    Args:
        *cases: The case ids that the function serves.
        initial_conditions: The model of the ``initial_conditions`` block that the
            function reads. `None` means the function declares no keys of its own and
            takes no block: it is called with the solver and the context only. A case
            that it serves may still state the library scalars of
            :class:`~neurde.config.components.initial_conditions.InitialConditions`
            (``density``, ``temperature``, ``pressure``, ``velocity``, ``height``),
            which the library reads. Any other key is refused, and the message names the
            function and the keys.

    Returns:
        A decorator that turns the function into an `Initializer`.
    """

    def register(paint: Callable[..., Painted]) -> Initializer[InitialConditions]:
        if initial_conditions is None:

            @functools.wraps(paint)
            def paint_without_block(
                solver: KineticSolver, ctx: InitializeContext, ic: InitialConditions
            ) -> Painted:
                del ic
                return paint(solver, ctx)

            return Initializer(cases, paint_without_block, InitialConditions)
        return Initializer(cases, paint, initial_conditions)

    return register


class Verifier:
    """
    One function that scores a rollout of one or more cases.

    Args:
        cases: The case ids that the function serves. At least one.
        verify: The function that scores the rollout.

    Raises:
        ValueError: If ``cases`` is empty.
    """

    def __init__(self, cases: tuple[str, ...], verify: VerifyCaseFn) -> None:
        if not cases:
            raise ValueError("a verifier serves at least one case id")
        self.cases = cases
        self.verify = verify

    def __call__(
        self,
        solver: KineticSolver,
        cfg: VerifyCfg,
        *,
        dim: int,
        artifacts: VerifyArtifacts,
    ) -> VerifyHookReturn:
        """Score a rollout with the registered function."""
        return self.verify(solver, cfg, dim=dim, artifacts=artifacts)


def verifier(*cases: str) -> Callable[[VerifyCaseFn], Verifier]:
    """
    Register a function as the verification of the cases it serves.

    Args:
        *cases: The case ids that the function serves.

    Returns:
        A decorator that turns the function into a `Verifier`.
    """

    def register(verify: VerifyCaseFn) -> Verifier:
        return Verifier(cases, verify)

    return register


def verifiers_of(module: types.ModuleType) -> dict[str, Verifier]:
    """
    Map each case id to the verifier that a module registers for it.

    Args:
        module: A group's ``verify.py``.

    Returns:
        The verifier of each case id.

    Raises:
        ValueError: If two verifiers serve one case.
    """
    by_case: dict[str, Verifier] = {}
    for name, value in vars(module).items():
        if not isinstance(value, Verifier):
            continue
        for case in value.cases:
            if case in by_case and by_case[case] is not value:
                raise ValueError(
                    f"{module.__name__}: case {case!r} has two verifiers "
                    f"(one of them is {name!r})"
                )
            by_case[case] = value
    return by_case


def initializers_of(
    module: types.ModuleType,
) -> dict[str, Initializer[InitialConditions]]:
    """
    Map each case id to the initializer that a module registers for it.

    Args:
        module: A group's ``initialize.py``.

    Returns:
        The initializer of each case id.

    Raises:
        ValueError: If two initializers serve one case.
    """
    by_case: dict[str, Initializer[InitialConditions]] = {}
    for name, value in vars(module).items():
        if not isinstance(value, Initializer):
            continue
        for case in value.cases:
            if case in by_case and by_case[case] is not value:
                raise ValueError(
                    f"{module.__name__}: case {case!r} has two initializers "
                    f"(one of them is {name!r})"
                )
            by_case[case] = value
    return by_case


def initializer_for(
    module: types.ModuleType, case: str
) -> Initializer[InitialConditions]:
    """
    Return the initializer that a module registers for a case.

    Args:
        module: A group's ``initialize.py``.
        case: The case id.

    Returns:
        The initializer of *case*.

    Raises:
        ValueError: If the module registers no initializer for *case*. The message lists
            what the module registers.
    """
    registered = initializers_of(module)
    if case not in registered:
        raise ValueError(
            f"{module.__name__} registers no initializer for case {case!r}; "
            f"it registers {sorted(registered)}"
        )
    return registered[case]


def load_parameters_calculator(
    simulation_name: str,
) -> Callable[[ParametersHookContext], BaseModel | None] | None:
    """
    Return the ``parameters`` hook of the initializers of a case's group.

    Return `None` when no initializer in the group's ``initialize.py`` has one. The
    returned function gives `None` for a case whose initializer has none. Loading the
    group module raises an error if the group has no ``initialize.py``.

    Args:
        simulation_name: The case, as ``<group>/<case>``.

    Returns:
        A function from a `ParametersHookContext` to the derived parameters, or `None`.
    """
    module = load_group_module(case_group(simulation_name), "initialize")
    registered = initializers_of(module)
    if not any(i.parameters_calculator for i in registered.values()):
        return None

    def calculator(ctx: ParametersHookContext) -> BaseModel | None:
        initializer = registered.get(ctx.case_id)
        if initializer is None or initializer.parameters_calculator is None:
            return None
        return initializer.parameters_calculator(ctx)

    return calculator


__all__ = [
    "Initializer",
    "initializer",
    "initializer_for",
    "initializers_of",
    "load_parameters_calculator",
    "verifier",
    "verifiers_of",
]

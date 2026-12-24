# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The loader of ``simulations/<group>/verify.py`` and the types of a verify hook.

``load_verify`` picks the verifier of a case from the module. ``run_case_verify`` calls it and
returns a ``VerificationReport``. ``VerifyArtifacts``, ``VerifyCaseFn`` and the other types
describe what a hook receives and returns.

The file is separate because the rollout protocol in ``neurde.verification.protocol`` and the
hooks of ``neurde.initialization.hooks`` import its types. They must not import the rollout
machinery. The loader sits between the report, which it imports, and the protocol, which imports
it.
"""

from __future__ import annotations

import types
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, Protocol, TypedDict

from neurde.config.project import case_group, load_group_module
from neurde.initialization.hooks import verifiers_of
from neurde.verification.report import VerificationReport

if TYPE_CHECKING:
    from neurde.solver.base import KineticSolver

type VerifyHookReturn = dict[str, Any] | VerificationReport
type VerifyCfg = Mapping[str, Any]


class VerifyArtifacts(TypedDict, total=False):
    """
    The in-process protocol output that a ``verify_<case>`` hook receives.

    :func:`~neurde.verification.protocol.in_process_rollout` always sets ``observables``,
    ``spatial_grid``, ``protocol``, ``steps`` and ``seed_analytic``.
    :func:`~neurde.verification.run.run_verification` sets ``run_dir`` and ``case_id``.

    Attributes:
        observables: The macroscopic fields by name, after the rollout.
        spatial_grid: The number of cells along each spatial axis.
        protocol: The protocol of the run, ``hold_analytic`` or ``spinup``.
        steps: The number of steps of the rollout.
        seed_analytic: Whether the run seeded the analytic state.
        run_dir: The run directory. It is set when the run has one.
        case_id: The id of the case.
        mass_rel: The relative drift of the mass over the rollout. It is set when the case
            monitors conservation.
    """

    observables: dict[str, Any]
    spatial_grid: list[int]
    protocol: str
    steps: int
    seed_analytic: bool
    run_dir: str
    case_id: str
    mass_rel: float


class VerifyCaseFn(Protocol):
    """The signature of a ``verify_<case_id>`` function."""

    def __call__(
        self,
        solver: KineticSolver,
        cfg: VerifyCfg,
        *,
        dim: int,
        artifacts: VerifyArtifacts,
    ) -> VerifyHookReturn:
        """Verify the case and return its report, as a mapping or a report object."""
        ...


type VerifyFn = VerifyCaseFn


def load_verify(simulation_name: str) -> tuple[VerifyFn, types.ModuleType]:
    """
    Load the verify entry point of a case.

    The function uses a module-level ``verify`` when the module has one. Otherwise it uses the
    verifier that the module registers for the case
    (:func:`~neurde.initialization.hooks.verifier`).

    Args:
        simulation_name: The case as ``<group>/<case_id>``.

    Returns:
        The verify function and the module it came from.

    Raises:
        AttributeError: If the module defines no ``verify`` and registers no verifier.
    """
    module = load_group_module(case_group(simulation_name), "verify")
    custom = getattr(module, "verify", None)
    if callable(custom):
        return custom, module
    registered = verifiers_of(module)
    if not registered:
        raise AttributeError(
            f"Module '{module.__name__}' does not define function 'verify' "
            "or register any verifier."
        )
    case_id = simulation_name.rsplit("/", 1)[-1]

    def verify(
        solver: KineticSolver,
        cfg: VerifyCfg,
        *,
        dim: int,
        artifacts: VerifyArtifacts,
    ) -> VerifyHookReturn:
        if case_id not in registered:
            raise ValueError(
                f"{module.__name__} registers no verifier for case {case_id!r}; "
                f"it registers {sorted(registered)}"
            )
        return registered[case_id](solver, cfg, dim=dim, artifacts=artifacts)

    return verify, module


def run_case_verify(
    simulation_name: str,
    solver: KineticSolver,
    cfg: VerifyCfg,
    *,
    dim: int,
    artifacts: VerifyArtifacts,
) -> VerificationReport:
    """
    Load the hooks of *simulation_name*, run the verify function and return a report.

    A hook that returns a mapping gets normalized to a :class:`VerificationReport`. The function
    fills in ``case`` and ``group`` from *simulation_name* when the report leaves them empty.

    Args:
        simulation_name: The case as ``<group>/<case_id>``.
        solver: The solver that holds the rolled-out state.
        cfg: The settings of the hook, such as ``gates``.
        dim: The number of spatial dimensions of the physics.
        artifacts: The output of the protocol rollout.

    Returns:
        The report of the case.

    Raises:
        TypeError: If the hook returns neither a mapping nor a ``VerificationReport``.
    """
    verify_fn, _module = load_verify(simulation_name)
    raw = verify_fn(solver, cfg, dim=dim, artifacts=artifacts)
    if isinstance(raw, VerificationReport):
        return raw
    if not isinstance(raw, Mapping):
        raise TypeError(
            f"verify hook for {simulation_name!r} must return a mapping or "
            f"VerificationReport, got {type(raw)!r}"
        )
    report = VerificationReport.from_mapping(dict(raw))
    if not report.case:
        report.case = simulation_name.rsplit("/", 1)[-1]
    if report.group is None and "/" in simulation_name:
        report.group = simulation_name.split("/", 1)[0]
    return report

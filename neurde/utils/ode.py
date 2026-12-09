# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Runge–Kutta tableaux, and the explicit one-step advance for a single tensor field.

The LODI boundary imports this file. It depends on torch and the plugin loader only, so the
boundary steps an ODE without a solver. A multi-field carrier such as ``LodiState`` packs into and unpacks
from a stacked tensor when it needs an RK step.

A method is a :class:`ButcherTableau` ``(A, b, c)``. The explicit presets are forward Euler,
explicit midpoint, Heun and classical RK4. The implicit presets are the two-stage Lobatto
IIIC and Radau IIA methods, which the stage time scheme of the finite-volume solver reads
(``solver.time_scheme.tableau``). ``register_tableau(name, tableau)`` adds one to
``TABLEAUX``, so code can name a tableau of a project.

The explicit advance :func:`rk_step` refuses an implicit tableau. The one caller of
``rk_step`` in the library is the LODI boundary. Its ``advance: rk4`` runs ``rk_step`` with
the default :data:`RK4`, and its ``advance: euler`` (the default) does not use this file.

Only an autonomous right-hand side ``f(y)`` is supported, with no explicit time
argument. ``rk_step`` does not read the node vector ``c``. The tableau stores it for
tableau identity and documentation.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import torch

from neurde.config.plugins import load_external_plugins
from neurde.utils.validate import require_choice

Tensor = torch.Tensor
RhsFn = Callable[[Tensor], Tensor]


@dataclass(frozen=True, slots=True)
class ButcherTableau:
    """
    A Runge–Kutta Butcher tableau, explicit or implicit.

    ``A`` is row-major. It is strictly lower-triangular for an explicit method
    (``A[i][j] == 0`` for ``j >= i``). The lengths of ``A``, ``b`` and ``c`` all equal
    the stage count ``s``.

    Args:
        A: The stage coefficients, ``s`` rows of ``s`` entries each.
        b: The weights, ``s`` entries.
        c: The nodes, ``s`` entries.

    Raises:
        ValueError: If the lengths of ``A``, ``b`` and ``c`` or of a row of ``A``
            differ.
    """

    A: tuple[tuple[float, ...], ...]
    b: tuple[float, ...]
    c: tuple[float, ...]

    def __post_init__(self) -> None:
        s = len(self.b)
        if len(self.c) != s:
            raise ValueError(f"ButcherTableau c length {len(self.c)} != b length {s}")
        if len(self.A) != s:
            raise ValueError(f"ButcherTableau A rows {len(self.A)} != b length {s}")
        for i, row in enumerate(self.A):
            if len(row) != s:
                raise ValueError(f"ButcherTableau A row {i} length {len(row)} != {s}")

    @property
    def stages(self) -> int:
        """The stage count ``s``, the length of ``b``."""
        return len(self.b)

    @property
    def explicit(self) -> bool:
        """Whether ``A`` is zero on and above its diagonal."""
        return all(entry == 0.0 for i, row in enumerate(self.A) for entry in row[i:])

    @property
    def stiffly_accurate(self) -> bool:
        """Whether the last stage is the step: ``A[-1] == b`` and ``c[-1] == 1``."""
        return self.c[-1] == 1.0 and self.A[-1] == self.b


TABLEAUX: dict[str, ButcherTableau] = {}
"""
The registered tableaux by lower-case name, filled by :func:`register_tableau`.

A caller of :func:`rk_step` reads the explicit ones by name. ``solver.time_scheme.tableau``
of a finite-volume case reads the implicit ones.
"""


def register_tableau(name: str, tableau: ButcherTableau) -> ButcherTableau:
    """
    Register a Butcher tableau under *name*.

    The name is what a caller of :func:`rk_step` or :func:`resolve_tableau` passes, and what
    ``solver.time_scheme.tableau`` of a finite-volume case names. A second registration of the same
    tableau is accepted. The name is lower case, because :func:`resolve_tableau` lowercases
    the name that it looks up.

    Args:
        name: The lower-case name that selects the tableau.
        tableau: The tableau.

    Returns:
        *tableau*, so that a module can bind it as it registers it.

    Raises:
        ValueError: If another tableau holds the name, or the name has a capital.
    """
    if name != name.lower():
        raise ValueError(f"RK tableau name {name!r} must be lower case")
    existing = TABLEAUX.get(name)
    if existing is not None and existing is not tableau:
        raise ValueError(f"RK tableau {name!r} is already registered to {existing!r}")
    TABLEAUX[name] = tableau
    return tableau


# Forward Euler (order 1).
EULER = register_tableau(
    "euler",
    ButcherTableau(
        A=((0.0,),),
        b=(1.0,),
        c=(0.0,),
    ),
)

# Explicit midpoint (order 2).
MIDPOINT = register_tableau(
    "midpoint",
    ButcherTableau(
        A=(
            (0.0, 0.0),
            (0.5, 0.0),
        ),
        b=(0.0, 1.0),
        c=(0.0, 0.5),
    ),
)

# Heun's method / explicit trapezoid (order 2).
HEUN = register_tableau(
    "heun",
    ButcherTableau(
        A=(
            (0.0, 0.0),
            (1.0, 0.0),
        ),
        b=(0.5, 0.5),
        c=(0.0, 1.0),
    ),
)

# Classical RK4 (order 4).
RK4 = register_tableau(
    "rk4",
    ButcherTableau(
        A=(
            (0.0, 0.0, 0.0, 0.0),
            (0.5, 0.0, 0.0, 0.0),
            (0.0, 0.5, 0.0, 0.0),
            (0.0, 0.0, 1.0, 0.0),
        ),
        b=(1.0 / 6.0, 1.0 / 3.0, 1.0 / 3.0, 1.0 / 6.0),
        c=(0.0, 0.5, 0.5, 1.0),
    ),
)


# The two-stage Lobatto IIIC method (order 2, implicit). Its stages sit at the two ends of
# the step.
LOBATTO_IIIC_2 = register_tableau(
    "lobatto_iiic_2",
    ButcherTableau(
        A=((0.5, -0.5), (0.5, 0.5)),
        b=(0.5, 0.5),
        c=(0.0, 1.0),
    ),
)

# The two-stage Radau IIA method (order 3, implicit). Its first stage sits a third of the
# way into the step.
RADAU_IIA_2 = register_tableau(
    "radau_iia_2",
    ButcherTableau(
        A=((5.0 / 12.0, -1.0 / 12.0), (0.75, 0.25)),
        b=(0.75, 0.25),
        c=(1.0 / 3.0, 1.0),
    ),
)


def resolve_tableau(name_or_tableau: str | ButcherTableau) -> ButcherTableau:
    """
    Return a Butcher tableau from a preset name, or pass a tableau through.

    The name is lowercased first. The external plugins load before a name is looked up,
    so the tableau of a project is a name. An unknown name raises the ``ValueError`` of
    :func:`~neurde.utils.validate.require_choice`, which lists the registered names.

    Args:
        name_or_tableau: A key of ``TABLEAUX`` (``euler``, ``midpoint``, ``heun`` or
            ``rk4`` and what a project registers), or a tableau.

    Returns:
        The tableau.
    """
    if isinstance(name_or_tableau, ButcherTableau):
        return name_or_tableau
    load_external_plugins()
    key = name_or_tableau.lower()
    require_choice("RK tableau", key, TABLEAUX, got=name_or_tableau)
    return TABLEAUX[key]


def rk_step(
    y0: Tensor,
    rhs: RhsFn,
    dt: float,
    tableau: str | ButcherTableau = RK4,
) -> Tensor:
    """
    Advance a field by one explicit Runge–Kutta step.

    ``rhs`` is the autonomous ``f(y)``. The default tableau is classical :data:`RK4`.
    The step resolves the tableau with :func:`resolve_tableau`.

    Args:
        y0: The state at the start of the step.
        rhs: Function that returns ``dy/dt`` for a state, same shape as the state.
        dt: The step size, in the time unit of ``rhs``.
        tableau: A preset name or a tableau. Default :data:`RK4`.

    Returns:
        The state after one step, same shape as *y0*.

    Raises:
        ValueError: If the tableau is implicit.
    """
    tab = resolve_tableau(tableau)
    if not tab.explicit:
        raise ValueError(
            "rk_step is explicit: the tableau has a nonzero A on or above its diagonal"
        )
    h = dt
    stages: list[Tensor] = []
    for i in range(tab.stages):
        yi = y0
        row = tab.A[i]
        for j, a_ij in enumerate(row[:i]):
            if a_ij != 0.0:
                yi = yi + (h * a_ij) * stages[j]
        stages.append(rhs(yi))
    y1 = y0
    for bi, ki in zip(tab.b, stages):
        if bi != 0.0:
            y1 = y1 + (h * bi) * ki
    return y1

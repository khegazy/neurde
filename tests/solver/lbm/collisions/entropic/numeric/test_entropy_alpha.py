# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The ELBM path length ``alpha``
(`neurde.solver.lbm.collisions.entropic.numeric.entropy_root.entropy_alpha`).

It is the nontrivial root of ``H(f + alpha (feq - f)) = H(f)``. For a state ``f = feq (1 + e)``
with mass and momentum conserved, ``alpha = 2 - S3 / (3 S2) + O(e^2)``, and
``|alpha - 2| ~ 0.09 e``: BGK to leading order, the subgrid dissipation at the next. The
entropies the root is defined by are ``O(1)`` and its balance ``O(e^2)``, so a root found by
Newton on the entropies alone is noise below ``e`` ~ 1e-5 in float64; the stabilizer takes the
series there. The reference states are D2Q9 (``feq`` the entropic product-form equilibrium at a
random velocity, ``f = feq (1 + e)`` with ``e`` projected onto the conserved moments) and their
roots were found in 60-digit arithmetic, then rounded to float64 as the solver sees them.
"""

from __future__ import annotations

import pytest
import torch
from neurde.constants import ELBM_ALPHA_PRECISION, ELBM_SERIES_S2_MAX
from neurde.solver.lbm.collisions.entropic.numeric.entropy_root import entropy_alpha
from tests.support.solvers import fresh_solver_for, rollout_from_observables

EPS = torch.finfo(torch.float64).eps
WEIGHTS = torch.tensor([4 / 9] + [1 / 9] * 4 + [1 / 36] * 4, dtype=torch.float64)

# (e, f, feq, exact alpha): see the module docstring.
STATES = [
    (
        1e-06,
        (
            0.4442093861742425,
            0.10582455441946427,
            0.10786551702745763,
            0.11653848567134527,
            0.11433342164436751,
            0.02569690451222364,
            0.02829852710908945,
            0.02999543523077745,
            0.02723776821103229,
        ),
        (
            0.44420947418024787,
            0.10582451619978545,
            0.10786547504910364,
            0.11653848278583742,
            0.11433341904677174,
            0.025696911874283003,
            0.02829853827497472,
            0.029995405235372214,
            0.02723777735362394,
        ),
        1.9999998681928,
    ),
    (
        1e-06,
        (
            0.4426262055075501,
            0.09659315553031117,
            0.10233037540956019,
            0.12676758358802132,
            0.11966045948786902,
            0.02233124556020342,
            0.029307242516768736,
            0.03427053878754701,
            0.026113193612169,
        ),
        (
            0.4426263575705246,
            0.09659317133856221,
            0.10233027934424321,
            0.12676756137440257,
            0.11966038649046477,
            0.022331264364993258,
            0.02930724694849251,
            0.03427056506931539,
            0.0261131674990015,
        ),
        1.9999998811385489,
    ),
    (
        0.001,
        (
            0.443359259335608,
            0.10552954316259781,
            0.12339675722344307,
            0.11648716008090772,
            0.09964088558847298,
            0.029372012017795508,
            0.03238519578071769,
            0.026151459302991387,
            0.023677727507465815,
        ),
        (
            0.4434164588613511,
            0.10551798960782936,
            0.12337972697663972,
            0.11646009173405876,
            0.09960011300436702,
            0.029360165796210667,
            0.03240478343704304,
            0.026159241646098105,
            0.023701428936402216,
        ),
        2.0000949130155403,
    ),
    (
        0.001,
        (
            0.44385357606708864,
            0.11540042746015762,
            0.10267869134578317,
            0.10682717674140023,
            0.11991823416405771,
            0.026651289474539,
            0.024677494775919837,
            0.028842120457561588,
            0.031150989513492208,
        ),
        (
            0.443887270536694,
            0.11533535530495398,
            0.10267458855072412,
            0.10677336777149815,
            0.11993955352398061,
            0.02667796744198098,
            0.024697512931287063,
            0.02885045575486182,
            0.031163928184019234,
        ),
        2.0000254407244658,
    ),
    (
        0.1,
        (
            0.41701224124320374,
            0.11498344237488407,
            0.12829462966876587,
            0.11082170254817317,
            0.11487404866847817,
            0.029890596742187987,
            0.03063309653029811,
            0.026877292870498577,
            0.026612949353510287,
        ),
        (
            0.44415898891817346,
            0.11209569318414944,
            0.11806677111575205,
            0.1099937483284536,
            0.10443095333498016,
            0.02979738535174114,
            0.029238644341501016,
            0.025861802384786296,
            0.026356013040462825,
        ),
        1.9924109802479277,
    ),
    (
        0.1,
        (
            0.4634683984059677,
            0.09018513123719864,
            0.11518778107145093,
            0.12189079665727634,
            0.10344026006809812,
            0.025138486850590905,
            0.03106047990386386,
            0.026712046704763903,
            0.02291661910078961,
        ),
        (
            0.44307893413257954,
            0.0978253896639617,
            0.11702727678950715,
            0.12542688466820484,
            0.10484678618193792,
            0.025837922029983623,
            0.0331281079242632,
            0.029680051894182116,
            0.023148646715379872,
        ),
        2.007142867242542,
    ),
]


def path_length(
    f: torch.Tensor, f_eq: torch.Tensor, *, graph: bool = False
) -> torch.Tensor:
    """The path length of one state; ``graph`` records an autograd graph, which sums the
    populations whole where it otherwise folds them one channel at a time."""
    result = entropy_alpha(
        f.clone().requires_grad_(graph).reshape(1, 9, 1, 1),
        f_eq.reshape(1, 9, 1, 1),
        WEIGHTS,
        s2_series_max=min(EPS / ELBM_ALPHA_PRECISION, ELBM_SERIES_S2_MAX),
        max_iterations=20,
        tolerance=EPS**0.5,
        floor=torch.finfo(torch.float64).tiny,
    )
    assert bool(result.converged.all())
    return result.alpha.reshape(())


@pytest.mark.parametrize(
    ("scale", "f", "f_eq", "exact"),
    STATES,
    ids=[f"e={scale:g}-{i % 2}" for i, (scale, *_) in enumerate(STATES)],
)
def test_the_path_length_is_the_isoentropy_root(
    scale: float, f: tuple[float, ...], f_eq: tuple[float, ...], exact: float
) -> None:
    """From ``e = 1e-6`` (the series) to ``e = 1e-1`` (Newton), to 1e-8 or better."""
    alpha = path_length(
        torch.tensor(f, dtype=torch.float64), torch.tensor(f_eq, dtype=torch.float64)
    )

    assert float(alpha) == pytest.approx(exact, abs=1e-8)
    assert abs(float(alpha) - 2.0) == pytest.approx(abs(exact - 2.0), abs=1e-8)


@pytest.mark.parametrize("graph", [False, True])
def test_a_state_at_equilibrium_is_bgk(graph: bool) -> None:
    f_eq = torch.tensor(STATES[0][2], dtype=torch.float64)

    assert float(path_length(f_eq, f_eq, graph=graph)) == 2.0


def test_the_channel_fold_finds_the_root_of_the_whole_population() -> None:
    scale, f, f_eq, _ = STATES[-1]
    f, f_eq = (torch.tensor(v, dtype=torch.float64) for v in (f, f_eq))

    torch.testing.assert_close(
        path_length(f, f_eq, graph=False),
        path_length(f, f_eq, graph=True),
        rtol=0.0,
        atol=1e-12,
    )


def test_the_mirror_stays_positive_where_the_populations_are_nearly_empty() -> None:
    """One population at 0.5 % of its equilibrium: the mirror ``f + alpha (feq - f)`` of that
    population reaches zero at ``alpha = 1.005``, and the root is not allowed past it."""
    f_eq = torch.tensor(STATES[0][2], dtype=torch.float64)
    f = f_eq.clone()
    f[1] = 0.005 * f_eq[1]
    f[0] = f[0] + (f_eq[1] - f[1])

    alpha = path_length(f, f_eq)

    assert 1.0 < float(alpha)
    assert bool(((f + alpha * (f_eq - f)) >= 0.0).all())


def test_a_nearly_quiet_fluid_has_no_cell_off_bgk_by_more_than_the_physics() -> None:
    """
    A 1e-4 density bump, 30 steps, no sources: the nonequilibrium is 1e-8 ..

    1e-6 and the
    root within 1e-4 of 2 everywhere. The stabilizer used to put a fifth of the cells between
    1.07 and 2.82.
    """
    n = 48
    solver = fresh_solver_for(
        "testing/minimal_weakly",
        f"case.discretization.spatial.grid=[{n},{n}]",
        "case.discretization.temporal.grid=30",
    )
    x = torch.arange(n, dtype=torch.float64)
    xx, yy = torch.meshgrid(x, x, indexing="ij")
    bump = 1e-4 * torch.exp(-((xx - n / 2) ** 2 + (yy - n / 2) ** 2) / 30.0)

    results = rollout_from_observables(
        solver,
        {
            "density": (1.0 + bump)[None, None],
            "velocity": torch.zeros(1, 2, n, n, dtype=torch.float64),
            "temperature": torch.full((1, 1, n, n), 1.0 / 3.0, dtype=torch.float64),
        },
        steps=30,
    )

    alpha = results["stability_scale"]
    assert float((alpha - 2.0).abs().max()) < 1e-4

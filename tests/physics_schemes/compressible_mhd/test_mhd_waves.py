# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The MHD wave cases (`simulations/compressible_mhd/{alfven,fast,slow}_wave.yaml`).

The initializer paints the wave of `neurde.reference.mhd_waves` and the reference of the
group evaluates the same wave later. The lattice step carries the first to the second, to
the damping of the scheme.
"""

from __future__ import annotations

import pytest
import torch
from neurde.initialization.loader import run_initialize
from neurde.reference.group import (
    load_group_field_reference,
    sample_group_field_reference,
)
from neurde.simulation.access import kinetic_solver_of
from tests.support.cases import compose_case
from tests.support.solvers import (
    build_solver,
    rollout_from_case_initialize,
    solver_default_dtype,
)

GROUP = "compressible_mhd"
GAMMA = 5.0 / 3.0
WAVES = ["alfven_wave", "fast_wave", "slow_wave"]


def small(case: str, n: int, steps: int, *extra: str):
    run_cfg = compose_case(
        f"{GROUP}/{case}",
        (
            f"discretization.spatial.grid=[{n},{n}]",
            f"discretization.temporal.grid={steps}",
            *extra,
        ),
    )
    return run_cfg, build_solver(run_cfg)[0]


def mesh(n: int) -> list[torch.Tensor]:
    return [torch.arange(n, dtype=torch.float64) + 0.5] * 2


def reference(case: str, n: int, t: float) -> dict[str, torch.Tensor]:
    module = load_group_field_reference(GROUP)
    assert module is not None
    fields = module.sample_field(mesh(n), t, case_id=case, gamma=GAMMA)
    assert fields is not None
    return fields


@pytest.mark.parametrize("case", WAVES)
def test_a_wave_case_paints_the_exact_wave_at_time_zero(case: str) -> None:
    n = 16
    run_cfg, solver = small(case, n, 4)
    with torch.no_grad(), solver_default_dtype(solver):
        initial = run_initialize(
            kinetic_solver_of(solver), run_cfg, run_cfg.simulation.discretization
        )
    painted = initial.fields.observables
    exact = reference(case, n, 0.0)
    torch.testing.assert_close(
        painted["density"][0, 0], exact["density"], rtol=0.0, atol=1e-13
    )
    torch.testing.assert_close(
        painted["pressure"][0, 0], exact["pressure"], rtol=0.0, atol=1e-13
    )
    for name in ("velocity", "magnetic_field"):
        torch.testing.assert_close(
            painted[name][0].movedim(0, -1), exact[name], rtol=0.0, atol=1e-13
        )


@pytest.mark.parametrize("case", WAVES)
def test_the_lattice_carries_a_wave_to_the_exact_field(case: str) -> None:
    """A quarter wave on 32 cells: a phase error shows as an error of the order of one,
    and what is left is the damping of the scheme, about 1 %."""
    n, steps = 32, 160
    run_cfg, solver = small(case, n, steps)
    _, recorded = rollout_from_case_initialize(
        solver, run_cfg, run_cfg.simulation.discretization, steps=steps
    )
    exact = reference(case, n, float(steps))

    def error(name: str) -> float:
        got = recorded[name][0]
        got = got[0, -1] if name in ("density", "pressure") else got.movedim(0, -1)[-1]
        want = exact[name]
        return float((got - want).norm() / (want - want.mean(dim=(0, 1))).norm())

    carried = (
        ("velocity", "magnetic_field")
        if case == "alfven_wave"
        else ("density", "velocity")
    )
    for name in carried:
        assert error(name) < 0.02, name


def test_a_case_with_no_wave_has_no_wave_reference() -> None:
    module = load_group_field_reference(GROUP)
    assert module is not None
    for case in ("orszag_tang_vortex", "no_such_case"):
        assert module.sample_field(mesh(8), 1.0, case_id=case, gamma=GAMMA) is None


def test_the_group_reference_has_the_components_of_the_case() -> None:
    """Three for the case with out-of-plane components, two for the in-plane one."""
    for case, components in (("alfven_wave", 3), ("fast_wave", 2)):
        fields = sample_group_field_reference(
            GROUP, mesh(8), 5.0, case_id=case, gamma=GAMMA
        )
        assert fields is not None
        assert fields["velocity"].shape == (8, 8, components)
        assert fields["magnetic_field"].shape == (8, 8, components)


def test_the_circular_wave_on_two_components_is_refused() -> None:
    """The wave moves the field along z: a run without it says so before it steps."""
    run_cfg, solver = small("alfven_wave", 8, 2, "~physics.parameters.dimension")
    with pytest.raises(ValueError, match="dimension: 3"):
        rollout_from_case_initialize(
            solver, run_cfg, run_cfg.simulation.discretization, steps=2
        )

# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
`neurde/kinetic/moments.py`: the sums the macroscopic variables are made of.

The moments of a population are the sums ``sum_q f_q`` and ``sum_q f_q c_q`` over the nodes of
its velocity set, whichever the nodes are: a lattice's (the same in every cell) or a frame of
each cell's own. They are checked here against the moments of a population built to have them:
``f_q = w_q rho (1 + c_q . u / theta)`` on the real D2Q9 set has density ``rho`` and momentum
``rho u``, and the same population in a frame moving at ``v`` has the momentum ``rho (u - v)``.
"""

from __future__ import annotations

import pytest
import torch
from neurde.kinetic.moments import (
    Moment,
    Term,
    first_moment,
    first_moment_of_nodes,
    second_moment_trace,
    spread_zeroth,
    summed_moments,
    zeroth_moment,
)
from neurde.simulation.access import kinetic_solver_of
from neurde.solver.base import BaseSolver
from tests.support.cases import compose_case
from tests.support.solvers import (
    fresh_solver_for,
    rollout_from_case_initialize,
)

GRID = (5, 4)
DENSITY = 1.3
VELOCITY = (0.02, -0.03)


def declared_moment(
    solver: BaseSolver, name: str, populations: dict[str, torch.Tensor]
) -> torch.Tensor:
    physics = kinetic_solver_of(solver).physics
    assert physics is not None
    return physics.moments(populations)[name]


def linear_equilibrium() -> tuple[torch.Tensor, torch.Tensor, float]:
    """
    ``f_q = w_q rho (1 + c_q .

    u / theta)`` on the grid, with the set's nodes and theta.
    """
    lattice = kinetic_solver_of(fresh_solver_for("testing/minimal")).lattice
    assert lattice is not None
    nodes = lattice.velocities.double()
    weights = lattice.weights(
        torch.full((1, 1, 1, 1), lattice.reference_temperature, dtype=torch.float64)
    ).reshape(-1, 1, 1)
    theta = lattice.reference_temperature
    flow = torch.tensor(VELOCITY, dtype=torch.float64)
    population = DENSITY * weights * (1.0 + (nodes @ flow / theta).reshape(-1, 1, 1))
    return population.expand(-1, *GRID)[None].contiguous(), nodes, theta


def test_the_zeroth_moment_of_a_population_is_its_sum_over_the_nodes() -> None:
    population, _, _ = linear_equilibrium()

    mass = zeroth_moment(population)

    assert mass.shape == (1, 1, *GRID)
    torch.testing.assert_close(
        mass, torch.full((1, 1, *GRID), DENSITY, dtype=torch.float64)
    )


def test_the_first_moment_of_a_lattice_population_is_its_momentum() -> None:
    population, nodes, _ = linear_equilibrium()

    momentum = first_moment(population, nodes)

    assert momentum.shape == (1, 2, *GRID)
    expected = DENSITY * torch.tensor(VELOCITY, dtype=torch.float64)
    torch.testing.assert_close(momentum[0, :, 0, 0], expected)
    torch.testing.assert_close(
        momentum, expected.reshape(1, 2, 1, 1).expand(1, 2, *GRID)
    )


def test_the_fused_first_moment_of_lattice_nodes_is_the_one_a_gemm_takes() -> None:
    """The one-pass sum the compiled step takes (a GEMM with two columns is far from the
    memory floor) is the same moment, in two and in three dimensions, non-integer nodes
    included."""
    generator = torch.Generator().manual_seed(3)
    for grid, nodes in (
        ((5, 7), torch.randn(9, 2, generator=generator, dtype=torch.float64)),
        ((3, 4, 5), torch.randn(19, 3, generator=generator, dtype=torch.float64)),
    ):
        population = torch.rand(2, nodes.shape[0], *grid, dtype=torch.float64)
        expected = torch.tensordot(population, nodes, dims=([1], [0])).movedim(-1, 1)

        torch.testing.assert_close(first_moment_of_nodes(population, nodes), expected)


def test_nodes_that_are_the_same_in_every_cell_are_a_set_per_cell() -> None:
    """``(Q, D)`` nodes and the ``(B, Q, D, *grid)`` set of every cell equal to them give
    the same moment: a lattice is the quadrature of a frame that does not move."""
    population, nodes, _ = linear_equilibrium()
    per_cell = nodes.reshape(1, *nodes.shape, 1, 1).expand(1, *nodes.shape, *GRID)

    torch.testing.assert_close(
        first_moment(population, per_cell), first_moment(population, nodes)
    )


def test_a_frame_moving_with_the_fluid_sees_no_momentum() -> None:
    """The nodes of a frame at ``v`` are ``c_q - v`` in each cell: the momentum there is
    ``rho (u - v)``, which is zero for the frame of the fluid's own velocity."""
    population, nodes, _ = linear_equilibrium()
    frame = torch.tensor(VELOCITY, dtype=torch.float64).reshape(1, 1, 2, 1, 1)
    peculiar = nodes.reshape(1, *nodes.shape, 1, 1) - frame

    momentum = first_moment(population, peculiar.expand(1, *nodes.shape, *GRID))

    torch.testing.assert_close(momentum, torch.zeros_like(momentum), rtol=0, atol=1e-15)


def test_the_second_moment_trace_is_the_sum_of_the_populations_over_the_squared_speeds() -> (
    None
):
    population, nodes, theta = linear_equilibrium()
    per_cell = nodes.reshape(1, *nodes.shape, 1, 1).expand(1, *nodes.shape, *GRID)

    trace = second_moment_trace(population, nodes)

    assert trace.shape == (1, 1, *GRID)
    flow = torch.tensor(VELOCITY, dtype=torch.float64)
    # sum w c^2 = D theta and the linear term is odd: rho D theta + 0
    expected = DENSITY * 2 * theta
    torch.testing.assert_close(trace, torch.full_like(trace, expected))
    torch.testing.assert_close(second_moment_trace(population, per_cell), trace)
    assert flow.numel() == 2


def test_a_moment_is_the_weighted_sum_of_its_terms_each_on_its_populations_own_nodes() -> (
    None
):
    """The energy of a gas with an internal population: ``(1/2) sum f |c|^2 + sum g``,
    where ``g`` has fewer nodes than ``f`` and none of them in the sum."""
    f = torch.rand(1, 16, 3, 3, dtype=torch.float64)
    g = torch.rand(1, 9, 3, 3, dtype=torch.float64)
    nodes = torch.randn(16, 2, dtype=torch.float64)
    energy = Moment("energy_density", Term("f", 2, 0.5), Term("g", 0))

    value = energy.evaluate({"f": f, "g": g}, {"f": nodes})

    expected = 0.5 * (f * (nodes * nodes).sum(-1).reshape(1, 16, 1, 1)).sum(
        dim=1, keepdim=True
    ) + g.sum(dim=1, keepdim=True)
    torch.testing.assert_close(value, expected)


def test_a_population_with_no_nodes_given_has_no_first_moment() -> None:
    with pytest.raises(KeyError, match="g"):
        Moment("momentum_density", Term("g", 1)).evaluate(
            {"g": torch.ones(1, 9, 2, 2)}, {"f": torch.ones(16, 2)}
        )


def test_a_vector_population_sums_over_its_own_node_axis() -> None:
    magnetic = torch.rand(2, 2, 9, 3, 3, dtype=torch.float64)

    value = Moment("magnetic_field", Term("B", 0, node_axis=2)).evaluate(
        {"B": magnetic}, torch.empty(0)
    )

    assert value.shape == (2, 2, 3, 3)
    torch.testing.assert_close(value, magnetic.sum(dim=2))


@pytest.mark.parametrize("node_axis", [1, 2])
def test_a_source_spread_by_the_weights_grows_the_zeroth_moment_and_not_the_first(
    node_axis: int,
) -> None:
    """The adjoint of the zeroth moment: the sum over the nodes grows by the rate, a first
    moment on a symmetric set not at all, for a scalar population and for a vector one
    (a rate of its own to each component)."""
    nodes = torch.tensor([-1.0, 0.0, 1.0], dtype=torch.float64)
    weights = torch.tensor([0.25, 0.5, 0.25], dtype=torch.float64)
    shape = (2, 3, 4, 4) if node_axis == 1 else (2, 2, 3, 4, 4)
    population = torch.rand(shape, dtype=torch.float64)
    rate = torch.rand(2, 1 if node_axis == 1 else 2, 4, 4, dtype=torch.float64)

    spread = spread_zeroth(population, weights, rate, node_axis)

    delta = spread - population
    torch.testing.assert_close(
        delta.sum(dim=node_axis), rate.reshape(delta.sum(dim=node_axis).shape)
    )
    first = (delta * nodes.view(*[1] * node_axis, 3, 1, 1)).sum(dim=node_axis)
    torch.testing.assert_close(first, torch.zeros_like(first), rtol=0.0, atol=1e-15)


def test_a_term_is_of_a_known_order_and_only_a_zeroth_one_has_another_node_axis() -> (
    None
):
    with pytest.raises(ValueError, match="order"):
        Term("F", 3)
    with pytest.raises(ValueError, match="node axis"):
        Term("F", 1, node_axis=2)
    with pytest.raises(ValueError, match="no terms"):
        Moment("density")


def test_a_population_is_paired_by_its_zeroth_terms_alone() -> None:
    """The energy of ``f`` is a second moment, so ``f`` is still the density's."""
    moments = (
        Moment("density", Term("f", 0)),
        Moment("energy_density", Term("f", 2, 0.5), Term("g", 0)),
    )

    assert summed_moments(moments) == {"f": "density", "g": "energy_density"}
    with pytest.raises(ValueError, match="both"):
        summed_moments((*moments, Moment("height", Term("f", 0))))


@pytest.mark.parametrize(
    ("case", "moment", "observable"),
    [
        ("testing/minimal", "density", "density"),
        ("testing/minimal_weakly", "density", "density"),
        ("testing/minimal_compressible", "density", "density"),
        ("testing/minimal_swe", "height", "height"),
    ],
)
def test_a_zeroth_moment_of_the_recorded_populations_is_the_recorded_observable(
    case: str, moment: str, observable: str
) -> None:
    """The populations' units are the moment's: summed as recorded they are the
    observable as recorded, in the case's own unit system."""
    solver = fresh_solver_for(case)
    run_cfg = compose_case(case)
    dists, observables = rollout_from_case_initialize(
        solver, run_cfg, run_cfg.simulation.discretization, steps=2
    )

    declared = declared_moment(solver, moment, dists)

    torch.testing.assert_close(declared, observables[observable])


def test_the_magnetic_field_is_the_sum_of_the_vector_population_over_its_nodes() -> (
    None
):
    """``Gmag`` is recorded ``(B, components, time, Q, *grid)``: one time slice of it
    has the solver's layout, with the nodes on axis 2."""
    case = "testing/minimal_mhd"
    solver = fresh_solver_for(case)
    run_cfg = compose_case(case)
    dists, observables = rollout_from_case_initialize(
        solver, run_cfg, run_cfg.simulation.discretization, steps=2
    )

    field = declared_moment(
        solver,
        "magnetic_field",
        {label: dist[:, :, 1] for label, dist in dists.items()},
    )

    torch.testing.assert_close(field, observables["magnetic_field"][:, :, 1])


def test_the_lbm_energy_population_carries_twice_the_energy_density() -> None:
    """``sum G = 2 rho E``: the declared ``energy_density`` is half of it."""
    case = "testing/minimal_compressible"
    solver = fresh_solver_for(case)
    run_cfg = compose_case(case)
    dists, observables = rollout_from_case_initialize(
        solver, run_cfg, run_cfg.simulation.discretization, steps=2
    )

    energy = declared_moment(solver, "energy_density", dists)

    torch.testing.assert_close(energy, 0.5 * dists["G"].sum(dim=1, keepdim=True))
    torch.testing.assert_close(
        energy, observables["density"] * observables["specific_energy"]
    )

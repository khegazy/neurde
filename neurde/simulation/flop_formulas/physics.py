# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The algorithmic FLOP formulas of the physics operations.

The file covers the BGK collision, the entropic Newton-Raphson stabilizer, the polynomial
equilibria and the MaxEnt Newton solves. It is a separate module of the package because
it needs no model config, unlike ``learned_closure`` and ``stabilizer``. The formulas are integer
arithmetic and the file imports no torch. The collisions and the equilibrium closures
import them from the package.
"""

from __future__ import annotations

# ---- Algorithmic FLOPs for LBM collision operators ----


def bgk_collision_flops(*, n_spatial_points: int, lattice_q: int) -> int:
    """
    Count the FLOPs of a BGK collision for one population.

    The collision is ``F + (Feq - F) / tau``, with a stabilized ``tau`` where one
    applies.

    Args:
        n_spatial_points: The number of spatial sites.
        lattice_q: The number of lattice velocities.

    Returns:
        The FLOPs, ``4 * n_spatial_points * lattice_q``.
    """
    return 4 * n_spatial_points * lattice_q


# ---- Algorithmic FLOPs for entropic Newton–Raphson stabilizer ----


def entropic_nr_setup_flops(*, n_spatial_points: int, lattice_q: int) -> int:
    """
    Count the one-time FLOPs before the NR loop: the positivity projection and ``H(f)``.

    Args:
        n_spatial_points: The number of spatial sites.
        lattice_q: The number of lattice velocities.

    Returns:
        The FLOPs, ``6 * n_spatial_points * lattice_q``.
    """
    n = n_spatial_points
    q = lattice_q
    # positivity mirror check ~ 3 N Q; H(f) ~ log + weighted sum ~ 3 N Q.
    return 6 * n * q


def entropic_nr_iteration_flops(*, n_spatial_points: int, lattice_q: int) -> int:
    """
    Count the FLOPs of one synchronized ``entropy_newton_step`` over the full grid.

    Args:
        n_spatial_points: The number of spatial sites.
        lattice_q: The number of lattice velocities.

    Returns:
        The FLOPs, ``20 * n_spatial_points * lattice_q + 5 * n_spatial_points``.
    """
    n = n_spatial_points
    q = lattice_q
    # H/H' at α (~10 N Q) + H at returned α (~10 N Q) + G/Gp/update (~5 N).
    return 20 * n * q + 5 * n


# ---- Algorithmic FLOPs for numeric equilibrium reconstructions ----


def polynomial_equilibrium_flops(
    *,
    n_spatial_points: int,
    lattice_q: int,
    spatial_dim: int,
) -> int:
    """
    Count the FLOPs of the second-order isothermal polynomial Maxwellian.

    The count is for one population.

    Args:
        n_spatial_points: The number of spatial sites.
        lattice_q: The number of lattice velocities.
        spatial_dim: The number of spatial dimensions.

    Returns:
        The FLOPs.
    """
    n = n_spatial_points
    q = lattice_q
    d = spatial_dim
    # ci·u (MAC over D), u², 1/T, polynomial terms, w*ρ*poly.
    return n * (2 * q * d + 2 * d + 8 * q + 3)


def swe_polynomial_equilibrium_flops(
    *,
    n_spatial_points: int,
    lattice_q: int,
    spatial_dim: int,
) -> int:
    """
    Count the FLOPs of the shallow-water product-form equilibrium.

    The equilibrium is [@Hosseini2025, Eq. 22].

    Args:
        n_spatial_points: The number of spatial sites.
        lattice_q: The number of lattice velocities.
        spatial_dim: The number of spatial dimensions.

    Returns:
        The FLOPs.
    """
    n = n_spatial_points
    q = lattice_q
    d = spatial_dim
    # zeta = P0/h + u² (2d), then per link and axis c², Psi (about 7) and the product.
    return n * (2 * d + 8 * q * d)


# ---- Algorithmic FLOPs for MaxEnt / Levermore Newton solves ----


def maxent_feq_residual_flops(
    *,
    n_cells: int,
    lattice_q: int,
    n_constraints: int,
) -> int:
    """
    Count the FLOPs of one MaxEnt ``feq = exp(log_w + λ·basis)`` and its residual.

    The residual is ``feq @ basis - t``.

    Args:
        n_cells: The number of cells.
        lattice_q: The number of lattice velocities.
        n_constraints: The number of moment constraints.

    Returns:
        The FLOPs,
        ``4 * n_cells * n_constraints * lattice_q + 2 * n_cells * lattice_q + n_cells * n_constraints``.
    """
    n = n_cells
    q = lattice_q
    p = n_constraints
    # λ @ basis.T (2 N P Q) + add (N Q) + exp (N Q) + feq @ basis (2 N Q P) + sub (N P)
    return 4 * n * p * q + 2 * n * q + n * p


def maxent_jacobian_solve_flops(
    *,
    n_cells: int,
    lattice_q: int,
    n_constraints: int,
) -> int:
    """
    Count the FLOPs of the Jacobian assembly, the Tikhonov term and the dense solve.

    The dense solve is batched and costs about ``(2/3) N P³``, as for an LU solve.

    Args:
        n_cells: The number of cells.
        lattice_q: The number of lattice velocities.
        n_constraints: The number of moment constraints.

    Returns:
        The FLOPs of the three parts together.
    """
    n = n_cells
    q = lattice_q
    p = n_constraints
    jacobian = 2 * n * q * p * p
    reg = n * p * p
    # Batched LU-style solve ≈ (2/3) N P³.
    solve = (2 * n * p * p * p) // 3
    return jacobian + reg + solve


def maxent_newton_executed_flops(
    *,
    lattice_q: int,
    n_constraints: int,
    residual_cell_evals: int,
    newton_cell_bodies: int,
) -> int:
    """
    Count the FLOPs of one ``maxent_newton_solve`` call from the executed counters.

    ``residual_cell_evals`` counts every feq and residual evaluation of a cell. It
    includes the outer checks, the line-search trials and the final feq.
    ``newton_cell_bodies`` counts the iterations of a cell that built a Jacobian and
    solved for ``delta``.

    Args:
        lattice_q: The number of lattice velocities.
        n_constraints: The number of moment constraints.
        residual_cell_evals: The cell evaluations of feq and the residual.
        newton_cell_bodies: The cell iterations that built a Jacobian and solved.

    Returns:
        The FLOPs.
    """
    unit = maxent_feq_residual_flops(
        n_cells=1, lattice_q=lattice_q, n_constraints=n_constraints
    )
    body = maxent_jacobian_solve_flops(
        n_cells=1, lattice_q=lattice_q, n_constraints=n_constraints
    )
    return residual_cell_evals * unit + newton_cell_bodies * body


def maxent_analytic_guess_flops(
    *,
    n_cells: int,
    lattice_q: int,
    spatial_dim: int,
) -> int:
    """
    Count the FLOPs of the closed-form isothermal MaxEnt warm start.

    The warm start is ``maxent_isothermal_initial_guess``. It costs ``O(N Q D)``.

    Args:
        n_cells: The number of cells.
        lattice_q: The number of lattice velocities.
        spatial_dim: The number of spatial dimensions.

    Returns:
        The FLOPs.
    """
    n = n_cells
    q = lattice_q
    d = spatial_dim
    # second_moment einsum, beta, logsumexp, alpha assemble — O(N Q D).
    return n * (4 * q * d + 4 * q + 4 * d + 8)

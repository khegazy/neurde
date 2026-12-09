---
kind: plan
area: lbm
status: partial
opened: 2026-07-20
---

# ALD impermeable particulate LBM

**Status:** partial. The inactive-interior solid, link updates under
motion and a mass-, momentum- and energy-conserving transfer of the gas of the cells an obstacle passes are implemented (below). Not implemented: bridge / lubrication contact
links, two-way force coupling, and a documented density-ratio range; a moving wall is
limited to Grad, and only the isothermal one is tested (item 4).

## Summary

Aidun, Lu, and Ding (ALD, 1998) developed a lattice-Boltzmann treatment of
impermeable solid particles suspended in fluid that, unlike the original Ladd
shell model, does not rely on a physically meaningful fluid interior. The
method targets arbitrary solid-to-fluid density ratios and moving obstacles
(sedimentation, shear, contact).

This is a different layer from the optional Ladd _population_ correction in
`neurde/solver/lbm/boundaries/walls/conditions/momentum.py`, which
only adjusts bounced-back incoming distributions for a prescribed wall
velocity.

## What is shipped

All under `neurde/solver/lbm/boundaries/walls/`:

| ALD concern                         | Implementation                                                                                                                                                               |
| ----------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Inactive solid volume               | `interior: fixed_equilibrium` on `solid_wall` (`WallManager.settle_ghost_cells`, `apply_post_stream`)                                                                        |
| Gas of the cells an obstacle passes | `CellTransfer` (`neurde/obstacles/transfer.py`: `hand_over`, `spread`), driven by `WallManager.remask`; shared with the finite-volume wall obstacles                          |

Stationary fixed-obstacle cases stay on the existing `solid_wall` path unless
an experiment opts into prescribed motion. Moving no-slip walls remain in the
[Semi-Lagrangian finite-volume solver](semi_lagrangian_finite_volume.md).

## Not implemented

1. **Near-contact treatment.** No bridge links or lubrication model for
   multi-obstacle cases.
2. **Two-way force coupling.** Obstacles move by prescription; no hydrodynamic
   force or torque is computed from links, so an obstacle cannot respond to the
   fluid ([MEA, Lorenz et al. 2009](mea_lorenz_2009.md)).
3. **Density-ratio range.** No documented solid-to-fluid density-ratio range or
   lattice assumptions for the particulate stack.
4. **Moving walls other than isothermal Grad.** A wall that moves is
   `reconstruction: grad` (`WallManager.require_movable` refuses any other): halfway has
   no wall velocity and Ladd's correction delivers about a seventh of it. The thermal wall
   is not constrained, so an adiabatic moving wall is accepted, and no test covers it
   (`test_moving_wall.py` is isothermal only). Adiabatic Grad moved the gas at about three
   quarters of the wall's speed (the energy population does not do the wall's work),
   measured before the ghost wall (not re-checked).
5. **One wall velocity per obstacle.** The engine's velocity is the whole obstacle's, so a face
   that does not move but has gas behind it is driven too (a box whose back is exposed).
   An obstacle with gas on every side needs a velocity per link: the grown geometry's
   boundary velocity.
6. **Staircase spikes.** Each cell a face crosses hands $\rho_0$ of mass to one cell: a
   spike of order $\rho_0$ that diffuses in a few cells, at every crossing. The plateau is
   within 0.3 % of the exact state; the transient is not smooth. A sub-cell treatment
   (cut cells, Bouzidi `q` on the moving link) is the fix.
7. **An open `neuman` end drains a quiet gas** on the `box_piston` strip: $\rho$ fell to
   $0.66$ at a far `neuman` face within the first 100 steps. Unrelated to obstacles; the
   moving-wall tests use a periodic strip.

## Acceptance criteria

- A translating impermeable obstacle conserves fluid mass across cover/uncover events
  (`test_moving_wall.py`, to round-off).
- Newly uncovered cells hold gas shared from their neighbours, not copied or made
  (item 6 is the remaining roughness).
- Fixed-obstacle regressions (cylinder halfway BB + interior hygiene) are
  unchanged unless intentionally migrated.
- Documented density-ratio range and lattice assumptions match the
  implementation (open: item 3).

## References

- Aidun, C. K., Lu, Y., and Ding, E.-J. (1998), “Direct analysis of particulate
  suspensions with inertia using the discrete Boltzmann equation,” _J. Fluid
  Mech._ 373, 287–311,
  [doi:10.1017/S0022112098002493](https://doi.org/10.1017/S0022112098002493).
- Ladd, A. J. C. (1994), “Numerical simulations of particulate suspensions via
  a discretized Boltzmann equation. Part 1. Theoretical foundation,”
  _J. Fluid Mech._ 271, 285–309,
  [doi:10.1017/S0022112094001771](https://doi.org/10.1017/S0022112094001771).

## See also

- [Corrected MEA (Lorenz et al., 2009)](mea_lorenz_2009.md)
- [Corrected MEA (Chen et al., 2013)](mea_chen_2013.md)
- [Lees–Edwards bulk shear](lees_edwards_shear.md)
- [Semi-Lagrangian finite-volume solver](semi_lagrangian_finite_volume.md)
- [LBM boundary conditions](../../lattice-boltzmann/boundary-conditions.qmd)

---
kind: plan
area: lbm
status: proposed
opened: 2026-10-13
---

# A heat-flux rate for the MRT collision

The Hermite MRT collision (`docs/lattice-boltzmann/collisions.qmd`) relaxes every mode of
Hermite order at most 2 at the physics' `1 / tau`. Shan and Chen (2008) give the third
order its own time, `tau_3`, which sets the thermal diffusivity
`kappa = (tau_3 - 1/2) theta` and so the Prandtl number: `tau_3 - 1/2 = (tau_2 - 1/2) / Pr`.

Not done, because nothing asks for it:

- The LBM thermal physics (`compressible_fluids`, kind `lbm`) is two populations. `G` carries
  the energy, and the Prandtl number enters as a post-collision correction on `G`
  (`tau_energy_from_momentum`, Saadat et al. 2019, Eq. 40-41). That correction is not a rate
  on the first-order modes of `G - Geq`: the quasi-equilibrium it relaxes toward carries
  the viscous work `2 (Pi - Pi_eq) . u` of `F`, which a per-order rate on `G - Geq` does
  not. Moving the Prandtl number into the collision would change the physics, and
  needs the thermal-diffusion mode checked against both.
- The single-population lattices (D2Q16, D3Q64; kind `finite_volume`) are the finite-volume solver, which has its own
  collision (`FiniteVolumeCollision`, with the Prandtl number).

When an LBM physics with one thermal population exists, the design is:

- `PopulationRelaxation` (`neurde/solver/lbm/collisions/population_relaxation.py`) gains the heat-flux time,
  `tau_3` from `Physics.thermal_relaxation_time`.
- The Hermite bases take `hydrodynamic_order: 3` for that population, so order 3 relaxes at
  `1 / tau_3` and the orders above it are ghost modes.
- A test: the decay rate of a thermal-diffusion mode against `kappa k^2`, as in Shan and
  Chen's Table 3, and independent of `tau_2`.

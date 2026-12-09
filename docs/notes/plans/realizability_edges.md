---
kind: plan
area: finite_volume
status: partial
opened: 2026-10-27
---

# The domain edges and the walls of the realizability limiter and the flux read

**Status:** partial. The edges and walls are built for the gas on both transports; what is left is listed under [Open](#open).

## What is covered

The cells past the faces of the domain are the ghost cells of the condition of each face
(`DomainEdges`, `neurde/solver/finite_volume/transport/ghosts.py`): the cell of the other end of a
periodic axis, a copy of the end cell at an open face, its mirror image at a reflective one,
the Maxwellian of a fixed state, and the masks of a split, strip or moving-shock face. Both
transports read the same cells:

- **The limiter** takes them for the Rusanov flux through a face of the domain and for the
  entropy bound of the end cell (`RealizabilityLimiter.beyond`, `DomainEdges.beyond`). The
  Rusanov flux through an inlet is the flux between the end cell and the state the inlet
  holds (not a flux of the cell), through an open face the flux of the cell, and through a
  reflective face the one against the mirror image, which carries no mass and no energy.
- **The flux-form read** (the semi-Lagrangian transport) reads its four-cell stencil past a face from
  the raw moments of those cells (`DomainEdges.extend` with `axes=[axis]`, so the axes a sweep
  does not move are not extended), and has `n + 1` faces on every axis. The window reads populations,
  so the cells at the face are taken to
  their raw moments, the condition acts on those and the ghost's populations
  are rebuilt from them (`DomainEdges.node_layers`); the ghost holds what the Grad contract
  preserves, which for a weakly compressible D2Q9 population is all of it (a reflective ghost is
  the exact mirror image of its cell, and a slip-walled box is the half of the periodic box twice
  as long to 1e-16 over 150 steps).

A solid cell is not a cell of the gas. Its state is the ghost of the wall (`GhostWalls.ghost_moments`
for the raw moments, `ghost_neighbours` for the observables the face's frame is taken from), the
sweep leaves its populations as they were (a stream against an obstacle made the cells deep inside
it non-finite otherwise), the limiter never asks it to be realizable or counts it among the
cells it blended, and the face between it and the gas has its mass flux removed
(`GhostWalls.wall_faces`, `WallFaces.stop_mass_flux`: a wall is impermeable, and the stencil of
a face past a corner of a staircase obstacle is not the mirror image that makes it so for a flat
one). The first-order flux through such a face is the Rusanov flux against the mirror image of
the gas cell (`Realizability.mirror`, a gas only: a physics without one is not limited around
a wall).

The ghost of an **adiabatic** wall at rest is the exact mirror image of its cell: every raw
moment of order `n` in the velocity is `(-1)^n` times the cell's. The Grad rebuild of the face
pass (`reconstruct_ghost_populations`) contracts a population toward its equilibrium to keep it
positive, which makes another gas of a strongly non-equilibrium cell (the second sweep of a
step sees the populations the first made), and the wall face then let 0.25 % of the energy of a
blast through in 60 steps; the mirror image holds it to roundoff. An isothermal or moving wall has
the ghost of `GhostWalls.ghost_state`, which is not a mirror (its temperature is the wall's), and
what crosses its face besides the mass is the heat the wall conducts.

Measured (GPU, fp64, CFL 0.5): the open tubes of the gas on the flux read agree with the face-flux
step (`sod/default` density error 2.4e-3 against 2.6e-3 in 3.7 s against 17.5 s, `lax/default`
1.04e-2 against 1.01e-2, `double_rarefaction/toro_2` 2.9e-2 against 4.0e-2 and the same mass
leaving through the ends), the oblique Sod tube on open 2-D faces (`oblique_riemann/default`,
density 8.5e-3 against 8.5e-3 in 3.7 s against 31 s; `boosted` 5.3e-3 against 5.4e-3 in 6.3 s
against 108 s), and the Mach 1.8 cylinder of `cylinder_sl` (an inlet, open faces and an isothermal
no-slip wall on a staircase obstacle) runs 1500 steps in 50 to 55 s with none refused where the earlier read at the
departure points took 378 s with one, and the three fields look the same.

## Open

- `compressible_mhd` on the finite-volume solver is a periodic box only: a face condition or an obstacle is refused
  (`CompressibleMhd.require_domain`, `neurde/physics/compressible_mhd/physics.py`; the condition of
  its field is not given), so none of this is exercised for it; its limiter has no `mirror`.
- A **wall that meets a periodic face** has no ghost cell across it (`mirror_sources` in
  `neurde/solver/finite_volume/boundaries/walls.py` does not wrap); the obstacles of the cases keep away from the
  faces of the box.
- A **free-slip wall** (the specular ghost, whose normal a window past a corner does not have) is
  refused by the semi-Lagrangian transport (`GhostWalls.refuse_for_semi_lagrangian`), in either
  gauge; so is a wall that moves. The face-flux transport takes both.
- The limiter's wall flux is the mirror image **at rest**: a moving wall's face has its mass flux
  removed, which the limiter's first-order flux agrees with, but its momentum and energy
  flux are the wall's at rest where it blends. The piston tests (the face-flux transport) pass.
- The **K3-TVD function** of the flux read follows the differences of the zeroth moment alone:
  where the density is uniform and the flow is not (a shear wave) it switches the reconstruction
  to first order and the decay of a shear wave is 1.83 times the viscous rate (1.01 without it).
- The vacuum: `docs/kinetic-theory/physics.qmd`.

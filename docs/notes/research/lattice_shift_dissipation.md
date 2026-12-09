---
kind: research
area: lbm
status: measured
opened: 2026-10-20
---

# The lattice shift and its dissipation: what the population clamp was hiding

**Status:** measured 2026-10-19 (D2Q9, `compressible_fluids`, float64, one RTX 5090; steps to
failure out of the case's horizon). The clamp is removed; the shifts below are the retune.
What is open is at the end.

## What was removed, and why

`enforce_positive` (the `entropic_bgk_positive` preset, 20 shipped cases) raised every
post-collision population to a floor. It came in with `numerical_stability_checks` on the
entropic BGK collision (Kareem, 2025-09-22, "for physical consistency"), became optional
(Antonio, 2025-09-29) and was moved to a preset by the Hydra port. No source gives a physical
reason for it.

On a shifted lattice the product-form equilibrium of the `extended` closure is non-negative
only where `T + v^2 >= |v|` and `T + v^2 <= 1` with `v = u - s` (one axis). The shipped
cylinder (T = 0.2, Mach 1.8, `u = 0.952`, `s = 0.4`) has `v = 0.552`: the equilibrium is
negative in **every** cell on the first step, and the clamp raised it there. Measured:

|                                                               | clamp on (shipped, `s = 0.4`)              | clamp off (`s = 0.55`)               |
| ------------------------------------------------------------- | ------------------------------------------ | ------------------------------------ |
| freestream                                                    | Mach 1.36 (rho 1.27, T 0.236)              | Mach 1.80 (rho 1, T 0.2)             |
| mass                                                          | about +2.4% on step 1, kept adding         | conserved                            |
| wake                                                          | none (`u_x > 0` right behind the obstacle) | a separated bubble of about 26 cells |
| post-shock pressure vs Rankine-Hugoniot at its own freestream | +5%                                        | -1 to -3%                            |
| stagnation pressure / Pitot                                   | 0.98 (of the drifted Mach)                 | 0.95 to 0.96                         |

A gas at rest with a shear wave (`s = 0.5`) gained 30% density and a spurious velocity of 0.35 in 150
steps with the clamp on; at `s = 0.25`, where the equilibrium is non-negative, the clamp never
fires. It is a mass and energy source that acts wherever the frame makes the equilibrium
negative, not a dissipation. Of the 14 low-Mach cases that selected it (shift zero or below 0.06), 12 were run both ways
and have the same final field ranges to the printed digits; the other two (the 40-step
`testing` minis) complete either way.

## Where the shift comes from

Frapolli, Chikatamarla & Karlin, "Lattice kinetic theory in a comoving Galilean reference
frame", _Phys. Rev. Lett._ **117**, 010604 (2016): the equilibrium is built in a frame moving
at `U`, the weights are Galilean invariant, the moment errors vanish where the local velocity
equals `U`. Their applications (_Entropy_ **22**, 370 (2020), Sec. 3.1: a diamond airfoil at
Mach 2.2 with `U = 1` at `T_0 = 1/3`) use an **integer** shift, so the lattice stays
space-filling and no interpolation is needed; nothing in them says how to pick `U` beyond
"match the mean flow". Neurde's fractional shifts are interpolated (`interpolate_lattice_shift`),
and that is where the dissipation comes from.

## The interpolation adds a viscosity, and that is what stabilises the run

- Linear interpolation adds `nu = alpha (1 - alpha) / 2` (`alpha` the fractional part of the
  shift, in `dx^2/dt`) to every population along the shifted axis: 0.0938, 0.1200, 0.1250 at
  `s` = 0.25, 0.4, 0.5, measured on a shear wave to four digits; none along an unshifted
  axis. The shipped cylinder's physical `nu` is 0.127. Cubic adds about 0.
- Cubic (any `s` tried), clamp off, Mach 1.8: fails at step 43 (`s = 0.2`), 151 (0.4), 85 (0.5).
  Linear: 0.5, 0.55 and 0.6 complete.
- Physical viscosity does not substitute (cubic at Re 150, 75, 30 fails within 10 steps).
- Positivity of the _populations_ is not what matters: the stable clamp-free runs have a
  negative equilibrium in about 75% of the cells.

## Stable shifts (clamp off, linear interpolation, impulsive start, full resolution)

| Case                                                                           | Mach | Completes                                                                 | Fails (steps)                                                                                            | Shipped now                          |
| ------------------------------------------------------------------------------ | ---- | ------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------- | ------------------------------------ |
| `flow_around_objects/cylinder`, `cylinder_mesh`, `cylinder_synthetic_pretrain` | 1.8  | 0.5, 0.55, 0.6                                                            | 0.0 (2), 0.2 (55), 0.4 (245), 0.45 (315), 0.65 (35), 0.7 (6)                                             | 0.55 (was 0.4)                       |
| same obstacle                                                                  | 1.5  | 0.3 to 0.55                                                               | 0.0 (22), 0.1 (83), 0.2 (263)                                                                            | n/a                                  |
| same obstacle                                                                  | 2.2  | none                                                                      | 0.2 to 0.8; best 0.5 at 144                                                                              | n/a                                  |
| `engines/scramjet`                                                             | 1.8  | 0.5, 0.55, 0.58                                                           | 0.3 (145), 0.4 (191), 0.45 (201), 0.6 (286), 0.7 (38)                                                    | 0.55 (was 0.4)                       |
| `motion/projectile_tube`                                                       | 1.2  | 0.0 to 0.45                                                               | 0.5 (246), 0.55 (111), 0.6 (34), 0.7 (7)                                                                 | 0.2 (was 0.5)                        |
| `ibm/cylinder_mesh`                                                            | 1.8  | 0.5, 0.55, 0.6 (with the Case 3 obstacle; the old blanked obstacle: none) | blanked: 0.0 (2), 0.1 (3), 0.2 (238), 0.25 (617), 0.3 (891), 0.35 (285), 0.4 (211), 0.5 (172), 0.55 (14) | 0.55 (was 0.4), with `volume_forced` |

The window moves up and narrows with the Mach number and closes by 2.2 on the blunt obstacle.
The shipped value is the centre of the window where there is one. The low-Mach cases keep their shifts and complete unchanged.

**`ibm/cylinder_mesh` was already broken, and the shift was not the cause.** With the clamp on it stopped
at step 38. The `interior: blanked` reservoir is not impermeable: the fluid streams into it (mass in at
the stagnation front, about +20 per step against a reservoir at the freestream pressure) and the mass
return shares it equally among all shell cells, so the density at the poles runs away. Skipping the
return completes at 0.4 and 0.55, `interior: fluid` completes at 0.4 only, and the excess is exactly zero
when an inner link wall makes the interior impermeable. The case now uses `ibm/cylinder_ma2`'s obstacle
(`volume_forced`, `cosine_1_5`, stiffness 0.5), which completes at 0.5, 0.55 and 0.6; its quality
against the link-wall twin is in Open. The mechanism and the Mach scaling are in
`docs/lattice-boltzmann/continuum-ibm.qmd` (caveat on `blanked`).

## What was tried for a gentler dissipation, and not adopted

All on the Mach 1.8 cylinder, clamp off, steps out of 1000 (a complete run is a pass):

| Physics                                                 | `s = 0.5`                  | Notes                                                                                       |
| ------------------------------------------------------- | -------------------------- | ------------------------------------------------------------------------------------------- |
| linear (shipped)                                        | completes                  | `nu` 0.125 along x, conservative, no new code                                               |
| cubic                                                   | 85                         |                                                                                             |
| cubic, monotone clip to the two (or four) neighbours    | 323 / 341                  | boundedness is not the missing piece                                                        |
| MUSCL (van Leer, minmod) point reads                    | 3                          | 100x less accurate on a smooth wave; diverges at `s >= 0.4`                                 |
| K3-TVD (`paper`, `symmetric`)                           | 382, 394                   | the near-obstacle flow is healthy for 360 steps; fails at far-field oblique waves           |
| K3-TVD symmetric + a conservative 3-point smoothing `D` | completes for `D >= 0.015` | window [0.5, 0.65]; no precedent in the literature for a constant knob on a shifted lattice |
| W4 (Reyhanian 2023), weights from the density           | 402                        | needs the same floor                                                                        |
| W4, each population's own weights                       | completes                  | not conservative: -3.2% mass in 150 steps on a smooth bump                                  |

K3-TVD was the one derived for this operator. The LBM-side limiter and the K3 point read
were deleted (commit 8d93d0089), so the K3 rows above can no longer be rerun from the repo;
the K3-TVD profile now lives in `k3_phi` (`neurde/solver/finite_volume/transport/flux_read.py`), the
limiter of the finite-volume flux-form read. It halves the dissipation needed, but no variant moves the low
edge of the window: at Mach 1.8 nothing stabilises `s <= 0.45` up to `D = 0.125`. The
dissipation sets a floor; the shift sets the window. And the bulk results of linear,
K3-TVD + `D = 0.015` and W4 agree to a few percent (shock standoff 44 to 46 cells, wall
pressure, wake length), so the extra machinery buys a lower numerical viscosity that these
metrics cannot show.

References read: Frapolli et al. (2016, 2020, above); Reyhanian, Dorschner & Karlin,
_Comput. Fluids_ **263**, 105947 (2023), Sec. 3 (K3-TVD, W4); Ricot, Marie, Sagaut & Bailly,
_J. Comput. Phys._ **228** (2009) (a filter on the populations, for high-Re BGK stability);
Bhadauria & Karlin, _Comput. Fluids_ **271**, 106152 (2024); Wilde, Kraemer, Reith & Foysi,
_Phys. Rev. E_ **101**, 053306 (2020) (abstract only); Ghadyani, Esfahanian & Taeibi-Rahni,
_Int. J. Mod. Phys. C_ (2015), doi 10.1142/S0129183115500060 (abstract only).

## Open

1. **Why the window is where it is.** Realizability of the equilibrium over the flow's
   states predicts a window that does not match (at Mach 1.8, 0.16 to 0.19 for the blunt obstacle,
   against a stable 0.5 to 0.6), because the dissipation lets runs survive unrealizable cells.
   No criterion gives the shift from the Mach number yet.
2. **Mach 2.2 and above on a blunt obstacle** has no stable shift on this lattice at T*ref 0.2.
   Not tried: the lattice reference temperature (the papers use 1/3), a positivity-preserving
   limiter on the macroscopic density and temperature (Zhang & Shu, \_J. Comput. Phys.* **229**
   (2010), not read), a higher-order lattice. The finite-volume solver does not need a shift and has obstacle walls (`neurde/solver/finite_volume/boundaries/walls.py`,
   [semi_lagrangian_finite_volume.md](../plans/semi_lagrangian_finite_volume.md)); a blunt obstacle at this Mach number on it is not recorded here.
3. **`ibm/cylinder_mesh` is not the link-wall twin.** At 0.55, clamp off, the freestream is Mach 1.80 and the
   stagnation pressure is 0.977 of Pitot (link wall 0.948), but it has no separated wake (the link wall
   a bubble of about 27 cells), no shoulder expansion (max speed 1.02 against 1.08), a post-shock
   pressure 8% under Rankine-Hugoniot (link wall 3%), and a hot spot on the rear surface
   (T 0.73 at (187, 145); the link wall peaks at 0.36 and an adiabatic stagnation is about 0.33).
   `thermal: isothermal` and `hybrid_dirichlet` stop within 10 steps at this Mach number.
4. **Low-Mach cases at a nonzero shift** (`ibm/cylinder_link_wall`, `cylinder_stationary`:
   0.05, 0.01) carry the interpolation diffusion of 0.0475 along x; unmeasured against a
   reference.

See also: a body force along a shift accelerates a periodic box at 1.2 F, and a shift across a viscous
flow adds this viscosity ([LBM forcing](../../lattice-boltzmann/forcing.qmd)).

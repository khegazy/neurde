---
kind: plan
area: lbm
status: proposed
opened: 2026-07-20
---

# Lees–Edwards boundary conditions for bulk shear

**Status:** proposed, future work. Neurde currently supports ordinary
`Periodic` faces via the streaming operator only. Lees–Edwards (LEbc) would
extend that to translationally invariant simple shear without Couette walls.

## Summary

Lees–Edwards boundary conditions generalize periodic boundaries for systems
undergoing linear shear: images adjacent across the shear-gradient plane are
offset in the flow direction by a time-dependent displacement, and velocities
are shifted by the corresponding Lees–Edwards velocity when particles (or
populations) cross that plane. The bulk remains translationally invariant —
unlike wall-driven Couette setups that bias near-wall structure.

Bindgen, Weik, Weeber, Koos, and de Buyl (2021) document a practical open
implementation (ESPResSo / DPD), including offset/velocity bookkeeping,
solver timing, and domain-decomposition constraints. That paper is the
reference for _implementation hygiene_ of LEbc. For neurde’s LBM path, the
same physical BC must be realized on discrete populations and streaming
tables; Wagner & Pagonabarraga and Lorenz et al. (2009) are the LBM-specific
companions.

## Why it matters here

| Use case                    | Role of LEbc                                                                |
| --------------------------- | --------------------------------------------------------------------------- |
| Bulk rheology / viscosity   | Impose \(\dot\gamma\) without solid walls                                   |
| Suspension shear            | Avoid Couette wall bias; match MEA Galilean tests                           |
| Shifted / frame-aware walls | Provide a clean shear benchmark independent of obstacle solids              |
| Corrected MEA validation    | High-shear / Lees–Edwards suites cited in [Lorenz 2009](mea_lorenz_2009.md) |

Ordinary `Periodic` cannot impose a mean shear rate. Couette via moving
obstacle or domain walls mixes wall-BC error with bulk rheology. LEbc
separates those concerns.

## Relation to the current repository

- Domain periodicity is stripped in the BC loader and handled inside streaming
  ([boundary-conditions.qmd](../../lattice-boltzmann/boundary-conditions.qmd)).
- There is no sliding-image offset, no population remapping across a sheared
  plane, and no Lees–Edwards velocity jump in the lattice API.
- Immersed particulate work ([ALD](ald_impermeable_particles.md),
  [MEA](mea_lorenz_2009.md)) will eventually want LEbc for bulk suspension
  shear; implementing LEbc first as a **domain / streaming** feature keeps that
  dependency clean.

## Scope when implementing

1. Config surface, e.g. a `LeesEdwards` (or extended `Periodic`) block with
   shear axis, gradient axis, and \(\dot\gamma\) or \(v\_{\mathrm{LE}}(t)\)
   (steady and, optionally, oscillatory).
2. Streaming / halo path: time-dependent integer+fractional offset across the
   shear plane, with a documented interpolation or Galilean remapping of
   populations (LBM literature; do not copy MD particle jumps verbatim).
3. Domain decomposition: neighbor wiring must respect the sliding image
   (Bindgen et al. discuss columnar constraints in the MD setting; LBM needs
   an analogous halo contract).
4. Diagnostics: recover linear \(u(y)\) profiles, stress / effective viscosity,
   and translational invariance checks (no spurious boundary layer at the
   shear plane).
5. Keep Couette / inlet–outlet cases on existing face BCs; LEbc is opt-in for
   bulk shear experiments.

## Acceptance criteria

- Steady LEbc produces a linear velocity profile to declared order without
  solid walls.
- Bulk stress / viscosity matches an independent estimate (analytic Newtonian
  or Green–Kubo / known benchmark) within tolerance.
- Translational invariance: shifting the measurement window along the gradient
  axis does not change mean profiles.
- Existing `Periodic` cases remain bit-identical when LEbc is off.
- Optional: single-particle or dilute suspension shear couples cleanly to the
  corrected MEA path.

## References

- Bindgen, S., Weik, F., Weeber, R., Koos, E., and de Buyl, P. (2021),
  “Lees–Edwards boundary conditions for translation invariant shear flow:
  Implementation and transport properties,” _Phys. Fluids_ 33, 083615,
  [doi:10.1063/5.0055396](https://doi.org/10.1063/5.0055396)
  ([arXiv:2104.12857](https://arxiv.org/abs/2104.12857)).
- Lees, A. W., and Edwards, S. F. (1972), “The computer study of transport
  processes under extreme conditions,” _J. Phys. C_ 5, 1921–1928,
  [doi:10.1088/0022-3719/5/15/006](https://doi.org/10.1088/0022-3719/5/15/006).
- Wagner, A. J., and Pagonabarraga, I. (2002), “Lees–Edwards boundary
  conditions for lattice Boltzmann,” _J. Stat. Phys._ 107, 521–537,
  [doi:10.1023/A:1014552714344](https://doi.org/10.1023/A:1014552714344)
  ([arXiv:cond-mat/0103218](https://arxiv.org/abs/cond-mat/0103218)).
- Lorenz, E., Caiazzo, A., and Hoekstra, A. G. (2009), “Lees–Edwards boundary
  conditions for lattice Boltzmann suspension simulations,” _Phys. Rev. E_ 79,
  036706,
  [doi:10.1103/PhysRevE.79.036706](https://doi.org/10.1103/PhysRevE.79.036706).

## See also

- [LBM boundary conditions](../../lattice-boltzmann/boundary-conditions.qmd)
- [Corrected MEA (Lorenz 2009)](mea_lorenz_2009.md)
- [Corrected MEA (Chen 2013)](mea_chen_2013.md)
- [ALD impermeable particles](ald_impermeable_particles.md)

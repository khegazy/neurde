---
kind: plan
area: ibm
status: partial
opened: 2026-07-20
---

# Continuum IBM leftovers

**Status:** core continuum IBM is **shipped** for LBM and for the finite-volume solver (compressible, weakly
compressible and shallow water; shallow water's momentum IBM is the finite-volume solver only). The
semi-Lagrangian finite-volume transport refuses continuum IBM obstacles.
Use the feature pages, not this file, as the method SSOT:

- [Immersed boundary](../../kinetic-theory/immersed-boundary.qmd) — shared contract
- [LBM continuum IBM](../../lattice-boltzmann/continuum-ibm.qmd) — kernels, thermal, verify, physics table
- [DUGKS compressible forcing](../../kinetic-theory/dugks-compressible-forcing.qmd)

This issue tracks **remaining gaps** only. Do **not** call link-based obstacle
bounce-back “IBM.”

## Open

| Item                                | Notes                                                                                                                                                                                                                           |
| ----------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Multi-rank assemble                 | Halo helpers landed; I/S remapping / ownership still open                                                                                                                                                                       |
| Finite 3D cylinder ghosts           | Hybrid Neumann classification incomplete for finite cylinders                                                                                                                                                                   |
| Soft-$T$ continuum gate             | Diffuse Peskin $Q$ shallower than geometric $H$; link-wall twin is sharp — see LBM page Case 2                                                                                                                                  |
| Nonzero `wall_temperature_gradient` | Lightly exercised; validate before production                                                                                                                                                                                   |
| Supersonic `ibm/cylinder_mesh`      | No wake and a hot rear surface against the link-wall twin; `blanked` is low Mach only (not impermeable); `isothermal` thermal stops within 10 steps at Mach 1.8 — see [lattice shift](../research/lattice_shift_dissipation.md) |
| Case 2 unseeded spin-up             | Optional Table 2 protocol without analytic seed                                                                                                                                                                                 |
| Case 3 `ibm/cylinder_ma2`           | Runs at \(D/\Delta x\) 20 and 40; paper resolution stops at step ~150 in the bulk (shock layer), not the IBM — see LBM page Case 3                                                                                              |
| Campaign `cylinder_finite_volume`            | Unit W+Q staging done and finite-volume physics tests in `tests/solver/finite_volume/test_continuum_ibm_physics.py`; full rollouts need explicit approval                                                                                         |

Related: [DUGKS forcing follow-ups](dugks_compressible_forcing_followups.md)
(dual lattices, HIT, Hermite campaign work).

## Relation to other issues

| Issue                                                                 | Overlap                                                         |
| --------------------------------------------------------------------- | --------------------------------------------------------------- |
| [ALD impermeable particles](ald_impermeable_particles.md)             | Moving impermeable solids / refill; particulate, not Peskin IBM |
| [MEA force/torque](mea_lorenz_2009.md), [Chen 2013](mea_chen_2013.md) | Hydrodynamic force from links; complementary reaction forces    |

## References

- Peskin, C. S. (2002), “The immersed boundary method,” _Acta Numerica_ 11, 479–517.
- Mittal, R., and Iaccarino, G. (2005), “Immersed boundary methods,” _Annu. Rev. Fluid Mech._ 37, 239–261.
- Lerogeron et al. (2025), Int. J. Numer. Methods Eng. **126**, e7647, [DOI 10.1002/nme.7647](https://doi.org/10.1002/nme.7647).

---
kind: plan
area: lbm
status: proposed
opened: 2026-07-20
---

# Corrected momentum exchange (Chen et al., 2013)

**Status:** proposed, future work. Complements
[Lorenz et al. (2009)](mea_lorenz_2009.md) with an explicit mass-transfer
correction to the momentum-exchange force. Implement when particle force/torque
accuracy under moving boundaries is required.

## Summary

Chen, Cai, Xia, Wang, and Chen (2013) show that conventional momentum-exchange
methods are accurate for still walls but can produce incorrect particle
dynamics for moving boundaries. Their diagnosis: the **initial momentum of the
net mass transfer** through the boundary at each time step is omitted from the
standard MEA. They propose a corrected MEA that includes that contribution,
with negligible extra cost, and demonstrate improved sedimentation accuracy and
Galilean invariance in a shear-flow test.

This is again a **force/torque** correction, not a replacement for halfway
bounce-back, the Ladd population term, or Grad wall reconstruction.

## Relation to Lorenz et al. (2009)

Both papers correct MEA Galilean / moving-boundary errors; they are complementary
references rather than mutually exclusive recipes:

| Paper                             | Emphasis                                                                                                          |
| --------------------------------- | ----------------------------------------------------------------------------------------------------------------- |
| Lorenz, Caiazzo & Hoekstra (2009) | Correction terms for dense / high-shear suspensions; coupling to moving BC + refill; Ladd vs ALD solid models     |
| Chen et al. (2013)                | Explicit accounting for initial momentum of net mass flux across moving links; sedimentation and shear benchmarks |

When implementing neurde’s force accumulator, evaluate both formulations (and
shared limit cases) against the same planar and particulate tests before
freezing a production MEA.

## Scope when implementing

1. Extend the MEA accumulator so each boundary link contributes the usual
   exchanged momentum **plus** the initial-momentum term associated with net
   mass transfer for moving walls (Chen et al.).
2. Verify still-wall forces reduce to the classical MEA (correction vanishes or
   is negligible when \(\boldsymbol{u}\_w = 0\) and no uncover mass flux).
3. Cross-check Galilean boost and elliptical sedimentation benchmarks against
   Chen et al. and against the Lorenz formulation
   ([mea_lorenz_2009.md](mea_lorenz_2009.md)).
4. Expose force/torque through diagnostics / IO without changing fluid
   population updates.

## Acceptance criteria

- Still walls: forces match uncorrected MEA to numerical noise.
- Moving walls: shear-flow Galilean test and sedimentation benchmarks improve
  relative to uncorrected MEA.
- No change to obstacle population conservation tests unless the wall rule
  itself is intentionally changed.

## References

- Chen, Y., Cai, Q., Xia, Z., Wang, M., and Chen, S. (2013),
  “Momentum-exchange method in lattice Boltzmann simulations of particle-fluid
  interactions,” _Phys. Rev. E_ 88, 013303,
  [doi:10.1103/PhysRevE.88.013303](https://doi.org/10.1103/PhysRevE.88.013303).
- Lorenz, E., Caiazzo, A., and Hoekstra, A. G. (2009), “Corrected momentum
  exchange method for lattice Boltzmann simulations of suspension flow,”
  _Phys. Rev. E_ 79, 036705,
  [doi:10.1103/PhysRevE.79.036705](https://doi.org/10.1103/PhysRevE.79.036705).

## See also

- [Corrected MEA (Lorenz et al., 2009)](mea_lorenz_2009.md)
- [ALD impermeable particulate LBM](ald_impermeable_particles.md)
- [Semi-Lagrangian finite-volume solver](semi_lagrangian_finite_volume.md)
- [LBM boundary conditions](../../lattice-boltzmann/boundary-conditions.qmd)

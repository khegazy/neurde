---
kind: plan
area: lbm
status: proposed
opened: 2026-07-20
---

# Corrected momentum exchange (Lorenz, Caiazzo & Hoekstra, 2009)

**Status:** proposed, future work. Relevant when obstacles need accurate
hydrodynamic force and torque, especially under Galilean transforms or strong
shear. Not a substitute for the fluid-side wall population rule.

## Summary

Lorenz, Caiazzo, and Hoekstra (2009) analyze standard momentum-exchange
algorithms (MEA) used to accumulate fluid–solid interaction forces in
particulate LBM. In dense suspensions and high-shear flows, the classical MEA
can lose accuracy or violate Galilean invariance. They propose correction terms
and combine them with careful moving-boundary / refill treatments.

Their paper also contrasts solid models (Ladd shell with interior fluid vs ALD
impermeable solids) and motivates removing the need to evolve interior fluid
via refill — aligned with neurde’s inactive-interior direction.

## Relation to the current repository

The optional Ladd term in
`neurde/solver/lbm/boundaries/walls/conditions/momentum.py` corrects
**unknown populations** after bounce-back. Lorenz et al. correct the
**force/torque diagnostic / FSI load** obtained by summing momentum exchanged
across boundary links.

```text
bounce-back / Grad wall  →  fluid populations
corrected MEA            →  force and torque on the obstacle
```

Neurde does not yet expose a production MEA force accumulator for obstacles
(no force or torque is computed or recorded from boundary links). Moving
geometry already exists (`WallManager.apply_control_poses` and
`apply_control_geometry_params`),
so the trigger for this issue, moving geometry or force/torque IO, has half
fired. The force layer is owned here once force/torque IO is required.

## Scope when implementing

1. Define a linkwise momentum-exchange accumulator consistent with the active
   wall population rule (halfway BB, Ladd population term, or Grad wall).
2. Apply the Lorenz–Caiazzo–Hoekstra correction terms needed for Galilean
   invariance at the orders relevant to the target lattice and Mach range.
3. Validate against simple Galilean tests (uniform boost of fluid + obstacle) and
   high-shear / Lees–Edwards-style cases where the uncorrected MEA fails.
4. Pair with the impermeable-solid refill path rather than relying on live
   interior fluid for newly uncovered nodes. The cell transfer exists
   (`neurde/obstacles/transfer.py`, driven by
   `WallManager.remask`); what is missing is
   near-contact (bridge / lubrication) treatment
   ([ALD issue](ald_impermeable_particles.md)).
5. Keep force evaluation outside the compiled collide/stream kernel if it uses
   irregular link indexing (same constraint as obstacle walls today).

## Acceptance criteria

- Force and torque on a translating/rotating obstacle are invariant (to declared
  tolerance) under a uniform Galilean boost of the reference frame.
- Agreement with benchmark drag/lift or sedimentation loads improves relative
  to uncorrected MEA on the documented test suite.
- Stationary-wall population conservation tests are unaffected.

## References

- Lorenz, E., Caiazzo, A., and Hoekstra, A. G. (2009), “Corrected momentum
  exchange method for lattice Boltzmann simulations of suspension flow,”
  _Phys. Rev. E_ 79, 036705,
  [doi:10.1103/PhysRevE.79.036705](https://doi.org/10.1103/PhysRevE.79.036705).
- Caiazzo, A., and Junk, M. (2008), “Boundary forces in lattice Boltzmann:
  Analysis of a momentum exchange algorithm,” _Computational. Math. Appl._ 55,
  1415–1423,
  [doi:10.1016/j.camwa.2007.08.004](https://doi.org/10.1016/j.camwa.2007.08.004).

## See also

- [ALD impermeable particulate LBM](ald_impermeable_particles.md)
- [Corrected MEA (Chen et al., 2013)](mea_chen_2013.md)
- [Lees–Edwards bulk shear](lees_edwards_shear.md)
- [Semi-Lagrangian finite-volume solver](semi_lagrangian_finite_volume.md)

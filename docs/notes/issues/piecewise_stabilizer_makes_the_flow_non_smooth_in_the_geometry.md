---
kind: issue
area: lbm
status: open
opened: 2026-12-03
---

# The piecewise stabilizer makes the flow a non-smooth function of the geometry

**Status:** open. Measured on one laminar case. The mechanism is a hypothesis.

## Summary

With `piecewise` as the stabilizer of `entropic_BGK`, a change of the wall position by 2e-5 of a cell changes the
drag coefficient at step 8000 by 2e-3, about 1 percent of its value. The same change gives the proportional response
of 3.7e-7 at the first perturbation that is smaller than that, and gives the exact proportional response at every
perturbation up to 1e-4 when the stabilizer is absent. The table and the setup are in
`docs/notes/research/airfoil_drag_smoothness_in_thickness.md`.

## What it breaks

A design loop that differentiates a finite-horizon objective with respect to a shape parameter needs the objective to
be a differentiable function of the parameter. The exact link fractions of an `Airfoil` give that with plain BGK. With
the stabilizer, the objective jumps by a finite amount under an arbitrarily small change, so a finite difference is
noise of 1e-3 and an adjoint has no derivative to find at the cells that switch.

The same switching can explain `symmetric_case_loses_mirror_symmetry.md`: a difference of 1e-15 between the two halves of
a symmetric case grows to 1e-4 in 100 steps. That is a _hypothesis_, and no run tests it.

## What is not known

- Which cells switch, and whether one cell is enough. The measurement is the drag, not the stabilizer field.
- Whether a flow that is stable only with the stabilizer (the Mach 1.5 case) has a smooth response with another
  stabilizer. `entropy_limiter` exists in `configs/collision/stabilizer/`, and no run has used it for this.
- Whether the plain entropic collision, which solves for the path length of its relaxation, is smooth where it is
  active. Without a stabilizer its path length is 2, so it equals BGK, and the run could not tell.

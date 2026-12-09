---
kind: issue
area: lbm
status: open
opened: 2026-12-03
---

# A mirror-symmetric Mach 1.5 case loses its symmetry within 100 steps

**Status:** open. Cause not found. Measured on the GPU with `launch.compile=true`.

## Measurement

The case `flow_around_objects/naca0012` has a mask that is exactly symmetric about the row 299.5 and a
symmetric initial state. The table gives the largest `|rho(x, y) - rho(x, 599 - y)|` over the fluid cells at
the saved steps. The second column is the same run with the airfoil replaced by a cylinder of radius 9 at
`center: [175.5, 300.0]`.

| step | airfoil | cylinder |
| ---- | ------- | -------- |
| 1    | 1.6e-15 | 2.1e-15  |
| 100  | 4.9e-6  | 1.2e-4   |
| 200  | 1.8e-2  | 1.5e-1   |
| 300  | 2.6e-2  | 1.3e-1   |
| 600  | 1.2e-1  | not run  |

The density range of the airfoil run is 2.0, so the asymmetry is 6 percent of the range at step 600. The
amplification from roundoff to 1e-4 takes 100 steps, which is an e-folding of about 4.5 steps. The cylinder shows the
same growth, so the cause is not specific to the airfoil.

## What is unknown

_Hypothesis, untested:_ the piecewise stabilizer switches on thresholds (14 percent of the cells are active on
average), and a switch at a roundoff-sized difference turns that difference into an O(1) local one. The stabilizer does
turn a change of the wall position of 2e-5 of a cell into a change of the drag of 1 percent on a laminar case
(`piecewise_stabilizer_makes_the_flow_non_smooth_in_the_geometry.md`). The symmetric case itself has not been run without
the stabilizer. The check is that run, at a lower Mach number where the case is stable, and a comparison of the growth.

A physical wake instability does not grow this fast. The result does not say that the run is wrong. It says that a
design loop that compares two nearby shapes sees differences of this size from the solver alone.

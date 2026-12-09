---
kind: plan
area: finite_volume
status: open
opened: 2026-10-28
---

# High-order reconstruction of the finite-volume transports: what is open

What is built, and what was measured, is in `docs/finite-volume/solver.qmd` ("Reconstruction")
and `neurde/solver/finite_volume/reconstruction/`: the slope limiters, `mp<K>` (odd `K >= 5`, the default
`mp5`), `teno<K>` (any `K >= 5`) and `teno<K>thinc` (`K` = 5, 6, 8), shared by the face-flux and
the semi-Lagrangian transports. This note holds the open items only.

## 1. THINC

`teno<K>thinc` (Takagi et al. 2023, Sec. 3, with the compact criterion and `beta = 2.3` of Yang et al.,
Phys. Fluids 38, 035110 (2026)) finds the discontinuities once per cell and axis from the density and the
pressure and steps every population in the cells it flags, in both transports (`solver.qmd`,
"Reconstruction"). The numbers there; what is open:

- **The Lax tube is not robust to it**: with `teno6thinc` its error is the same on the semi-Lagrangian read, 20 %
  larger on the face-flux step, and 32 % and 75 % larger with `teno5thinc` and `teno8thinc` on the read; it depends
  on which observables flag (density alone 54 % worse, with the velocity in the criterion 44 %, density and pressure
  and pressure alone neutral: the table of `solver.qmd`). The shock is sharper and the density behind it peaks at
  1.50 where `teno6`'s peaks at 1.32. Not examined: why (the flags of the contact, where the density jumps and
  the pressure and the velocity do not; a population that is not monotone across a flagged cell is flat, so the
  cell holds a mixture of a step, a flat profile and a polynomial); the significance threshold
  (`THINC_SIGNIFICANCE = 0.01`, not tuned); `beta`; flags that must hold in two neighbouring cells; the flags of a
  weak discontinuity (the head and tail of a rarefaction fan, where the derivative jumps).
- A jump of the velocity alone (a vortex sheet) is not stepped; with the velocity in the criterion the Sod and
  strong-shock errors were a little smaller and the Lax tube's 44 % larger.
- The gain at the strong shock is small on the semi-Lagrangian read (3 %) and 11 % on the face-flux step;
  that the viscosity of the BGK gas bounds it is suspected, not separated (a run at another viscosity would).
- `teno8thinc` overshoots 18 % on the 100-cell, ten-period scalar (6 % without the step) and `teno5thinc`
  14 % (9 %); `beta = 3` was sharper on the scalar and is where Yang et al. put the onset of anti-diffusion.
- No 2-D flow with an obstacle (the cylinder) and no compiled solver run has been made with a step; the
  conservation test of a smooth periodic box (`slow`) passes on the face-flux step and on the flux read.
- `mp<K>` has a mask of its own, the faces its constraint changes, which could say where a discontinuity
  is without the TENO flags: a coupling of the default to THINC is not tried.
- The flags are computed per step and axis on two fields, one compiled kernel (a compiled run), and are
  not cached between the semi-Lagrangian read's axes and the face pass.

## 2. TENO

- The strong shock on the face-flux step is 17 to 19 % worse than `mp5` for every `K` from five
  to eight (2.65e-2 against 2.27e-2; a rerun of `teno6` gave 2.81e-2, see `solver.qmd`), so it is not the order; what the median limit of `mp5` does
  there that the TENO selection does not is not found.
- The cut-off (1e-7 for `K >= 6`, 1e-5 for five points) and the sixth-order `tau` for odd
  `K >= 7` are the paper's, not tuned; `K` above 8 is not run in the solver.
- Where a candidate is cut the profile is the face's convex combination: accurate at the face,
  third order inside, which is not what a read at another position near a discontinuity wants.

## 3. The interior of a limited MP cell

Where the MP constraint changes a face value, `mp<K>` takes the parabola of the average and the
limited values: robust, but third order inside a cell the limiter clips, and it overshoots 1.2
to 1.6 % on the scalar composite wave. The polynomial plus the parabola of no average that gives
it the limited faces overshoots 0.03 % there but leaves a bump inside a clipped cell at a spike
(the first sample of the strong shock's hot/cold face has no physical moments, and the
semi-Lagrangian strong shock is 2.13e-2 against 2.07e-2). A profile between the two (the
correction scaled by how far the polynomial leaves the range of the neighbours, or the Zhang-Shu
scaling of the polynomial to the limited faces) is not tried.

## 4. Moving walls

The wall defect that `mp5` exposed is fixed (`solver.qmd`, "Moving walls"). Left:

- the start-up Couette channel runs on `van_leer` in its test (`PAPER_SLOPE`): its lid is read
  at 3.1 % of its speed by `mp5` against a bound of 3 %, a tangential wall (no sweep), not
  diagnosed;
- the advancing piston rings at 5e-3 in the plateau with `mp5` (2e-5 with `van_leer`), probably
  the overshoot of the shock the piston drives and not the wall's, not separated;
- the mass of the fluid is the swept mass to within the gas of the cell the wall is crossing
  (57.009 against 57 retreating, 37.6 against 37 advancing, 64 cells), measured at the end of
  300 steps only; an exact ledger of the mass each face passes per wall would make it exact.

## 5. The mirror test of the limiter

The limited tube of `test_gas_realizability` (a front 1e5 high, a hot and a cold gas) differs
from its mirror image by 1e-3 with `mp5` and by 1e-8 with `van_leer`, and the reconstruction
itself is exactly symmetric (the profile of the reversed cells at `-x` is the profile at `x`,
tested on random windows). The tests pin `van_leer`; a selection of stencils that turns roundoff
into a branch is suspected, not shown.

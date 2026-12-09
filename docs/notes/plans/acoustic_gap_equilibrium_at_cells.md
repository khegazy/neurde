---
kind: plan
area: acoustic
status: deferred
opened: 2026-11-02
---

# Acoustic interface gaps: the run's own equilibrium at the gap cells

**Status:** open, an idea to revisit when a learned equilibrium runs where the speed varies.
Measured 2026-11-02 on `acoustic-interface-gap-fix` (on #285), CPU float64 unless stated.

## Summary

A point that the step reads in an interface's gap is read as the node `x_s` plus the change of
the equilibrium from `x_s` to the point (`neurde/physics/acoustic/interface.py`, "The gaps" in
`docs/kinetic-theory/physics.qmd`). The change is evaluated as the equilibrium's first-order
part, `w_i (Delta rho + rho_0 e_i . Delta u / theta)`, which every analytic closure shares. It
is not the run's own equilibrium. A learned closure would differ from it by the error of its
own slope.

Calling the run's own equilibrium instead makes the correction exact for any closure, a
learned one included. Done on the whole grid, as it can be today, that is too slow and refuses
media the linear form handles. Done only at the gap cells, it would be neither.

## What was measured: the whole-grid variant

The variant computes `F_eq(point) - F_eq(x_s)` with the run's equilibrium. `F_eq(x_s)` is
`fields.dists[key]`, the step's own. `F_eq(point)` comes from `equilibrium_on_observables` on the
whole grid, with the point's density and velocity substituted at `x_s`. There is one such
evaluation per site: the transmitted part's departure, the reflected part's partner, and the
stream's departure. `after_stream` takes the equilibria (`EquilibriumSet`) for it.

Against the linear form (commit f9fcbfdf vs e3c3bfd2, local branches `gapcmp-fullgrid` and
`gapcmp-linear`):

|                                                                       | Linear (shipped)  | Whole-grid                                                                    |
| --------------------------------------------------------------------- | ----------------- | ----------------------------------------------------------------------------- |
| Timing, stability, layered rel-L2                                     | identical         | identical                                                                     |
| Field vs the full polynomial, amplitude 1e-4 / 5e-2                   | 7.6e-7 / 6.6e-4   | 1e-10 / 2e-13 (roundoff)                                                      |
| Step time over a medium with no gaps, CPU 256²                        | +7–10 %           | +45–54 %                                                                      |
| Step time, GPU 512² (float32 / float64)                               | +13–18 % / +2–9 % | +73–160 % / +57–66 %                                                          |
| Media refused                                                         | none              | a ramp ending at an interface; a destination about 3.6× as fast as the source |
| `test_every_link_the_stream_carries_across_an_interface_is_scattered` | passes            | fails (the ramp)                                                              |

**Cost.** Profiled: each entropic evaluation on the whole grid takes about 4 ms of a 33 ms step,
and the variant adds three. Each is computed over all 9 populations at every node, and less
than 1 % of the result is kept. A learned closure would make this worse, not better.
`mlp_exponential` costs about 50k multiply-adds per node, against about 100 operations per
population for the polynomial. Training (`train_solver`) would also backpropagate through the
three extra evaluations.

**Refusals.** One evaluation over the grid holds one value per node. A node read at two gap
points in one step therefore has no slot for the second. That happens behind a ramp, or with
a destination several times as fast as the source.

## What would remove both: evaluate at the gap cells only

`BaseEquilibrium.at_cells` evaluates the equilibrium on a `CellSet` alone. It runs cell-local
only when `self.cell_local and self.context.link_frame.has_unit_links`. Otherwise it evaluates
on the grid and reads the cells, and the links are not unit length wherever the speed varies.
With a cell-local path for fractional link scales, built in the link frame of `x_s`'s medium:

- the cost is proportional to the gap entries (a few hundred per interface), independent of
  the closure;
- every gap point is its own entry, so nothing is refused;
- the correction is exact for any closure, a learned one included.

## When to revisit

- Lifting `LearnedEquilibrium`'s refusal of non-unit links (`learned.py`, ICLR rerun plan,
  step 4). Today a learned closure never meets the gap correction: it is refused wherever the
  speed varies, and with `n = 1` throughout every point the step reads is a node.
- A run with a large amplitude or a mean flow. The linear form's error grows with the wave
  amplitude times the wave velocity (1e-2 × amplitude in rel-L2 at 1e-4 to 5e-2).

Then compare the linear form with the cell-local one on a trained network before choosing.

## Reproduce

The comparison suite (timing, stability, amplitude sweep, layered rel-L2, wavefields, step
time) and the variants' commits are kept outside the repository. Re-create the variant by
replacing `GapCorrection.__call__`'s first-order change with the `equilibrium_on_observables`
difference above.

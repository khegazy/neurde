---
kind: research
area: lbm
status: measured
opened: 2026-12-03
---

# Airfoil drag as a function of the thickness: halfway links, exact link fractions and the piecewise stabilizer

Measured 2026-12-03 on the GPU with `launch.compile=true`. The question: can a design loop differentiate the drag of an
airfoil with respect to its thickness, with the wall treatments that the repository has? Claims are _measured_ unless
marked _hypothesis_.

## Setup

- Case `flow_around_objects/naca0012_laminar`: Mach 0.1, chord Reynolds number 100, chord 40 cells, 480 by 200 cells,
  weakly compressible and isothermal. The leading edge is at `[100.5, 100.0]` in the authored position, which is the
  cell coordinate `[100.0, 99.5]`.
- The thickness ratio is `++case.obstacles.0.thickness=t`. At `t = 0.12` the half thickness at the maximum is 2.4
  cells, and a change of 0.0005 in `t` moves the surface by 0.01 cell.
- The drag is the momentum balance on a rectangle around the section, read from the saved fields. At a steady state the
  three rectangles that were tried agree to 3e-5 in the drag coefficient, and the lift of the symmetric section is 1e-5.
- The finite-horizon objective is the drag coefficient at step 16000, and the one-step perturbation tests use steps 8000
  and 16000 of the same run. A run with the same mask and the same settings gives the same number.

## With plain BGK and exact link fractions the drag is smooth in the thickness

The collision is `BGK`, and the wall states `geometry: bouzidi`. The mask is that of `t = 0.1414`, which does not
change for the perturbations of the table.

| change of the thickness | change of the drag coefficient | ratio |
| ----------------------- | ------------------------------ | ----- |
| 1e-8                    | 3.9e-9                         | 0.393 |
| 1e-7                    | 3.9e-8                         | 0.392 |
| 1e-6                    | 3.9e-7                         | 0.392 |
| 1e-5                    | 3.9e-6                         | 0.392 |
| 1e-4                    | 3.9e-5                         | 0.392 |

Across a window of 11 thicknesses from 0.1385 to 0.1455, which holds three flips of a symmetric pair of cells (156, 158,
160 and 162 solid cells), the exact fractions give a drag whose slope with respect to the thickness is 0.34 to 0.46
on every interval, and 0.386 over the window. The rms residual about a straight line is 3.1e-5. The slope does not
break at a flip.

Halfway links give a drag that does not change at all between two thicknesses of the same mask, and that jumps at a
flip:

| flip pair                 | jump of the drag coefficient |
| ------------------------- | ---------------------------- |
| between 0.1395 and 0.1405 | 7.8e-4                       |
| between 0.1415 and 0.1420 | 4.9e-4                       |
| between 0.1420 and 0.1430 | 5.0e-4                       |

The derivative of the halfway drag with respect to the thickness is zero except at the three flips. The jump of one pair is 16 to 25 times the residual
of the exact fractions about their line.

## The piecewise stabilizer makes the response rough

With the stabilizer that the case ships (`piecewise`, on the entropic collision), the same perturbations of the
exact-fraction case give:

| change of the thickness | change at step 16000 | change at step 8000 | linear prediction (0.37 times the change) |
| ----------------------- | -------------------- | ------------------- | ----------------------------------------- |
| 1e-8                    | 3.7e-9               |                     | 3.7e-9                                    |
| 1e-7                    | 3.7e-8               |                     | 3.7e-8                                    |
| 1e-6                    | -9.4e-7              | +2.1e-3             | 3.7e-7                                    |
| 1e-5                    | -1.1e-3              |                     | 3.7e-6                                    |
| 1e-4                    | -1.6e-3              |                     | 3.7e-5                                    |

A change of the thickness of 1e-6 moves the wall by 2e-5 of a cell, and the drag at step 8000 changes by 2e-3, about
1 percent. The entropic collision without a stabilizer gives the numbers of the plain BGK run to the last digit at the four
perturbations that were run (0, 1e-7, 1e-6 and 1e-5), so the stabilizer is the part that breaks the response. _Hypothesis:_ the stabilizer picks one of its scales cell by cell
with thresholds on the departure from equilibrium, and a perturbation that moves one cell across a threshold changes
the state of that cell by a finite amount.

Over the window of 11 thicknesses the drag with the stabilizer and the exact fractions changes by up to 1.6e-3 between
two thicknesses that differ by 0.0001, where the smooth response gives 4e-5. The rms residual about a line is
8.1e-4, 26 times that of the run without the stabilizer.

## Steady-state drag with the stabilizer is not a clean measurement

The runs with the stabilizer carry two slow motions after the start:

- an acoustic mode of the box with a period of about 1600 steps (twice the length of the box over the sound speed is 1664)
  and an amplitude of 2.3e-4 in the drag coefficient (halfway, `t = 0.15125`);
- a slow motion of 2e-3 peak to peak and a period above 40000 steps (Bouzidi, `t = 0.13875`: 0.2472 at step 30000,
  0.2452 at step 50000, 0.2468 at step 68000).

A drag read at one step of a run to step 44000 therefore scatters by 1e-3 between neighbouring thicknesses. The sweep
of that kind is not used above. Some thicknesses do converge: at `t = 0.12` the drag coefficient changes by 8e-6 between
steps 40000 and 44000. The runs without the stabilizer were not carried past step 16000.

## What the measurements do not cover

- The immersed boundary: an airfoil has no markers yet.
- One flow (Reynolds number 100, Mach 0.1) and one parameter (the thickness). The camber, the pitch and a change of
  the chord are not measured.
- The horizon: 16000 steps. A reverse-mode pass through that many steps is not built, so its memory and cost are
  unknown.
- BGK at Mach 0.1 only. A flow that needs the stabilizer to stay finite (the Mach 1.5 case) has no smooth response
  from this measurement.

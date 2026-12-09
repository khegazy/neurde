---
kind: research
area: physics
status: measured
opened: 2026-11-27
---

# The MHD lattice against the exact Riemann solutions, and the solver against an independent code

**Status:** measured on 2026-11-27 at the commit that adds `neurde/reference/riemann/mhd_1d.py`. The lattice runs are on the
desktop (RTX 5090 host, CPU, float64). The comparison with the other code ran on the Mac.

## The solver against an independent solver

The Julia package ExactMHDRiemannSolver (MIT, M. Torrilhon) has a file of 355 problems that the original C code of
[@Torrilhon2002] solved, with 8 decimals, and a file of 2000 random problems of the same kind (ratio of specific heats 5/3, non-planar,
normal field from 0.3 to 2.3). Both files are in that repository, and neurde does not hold them.

| Check                                                                      | Result                                          |
| -------------------------------------------------------------------------- | ----------------------------------------------- |
| The states beside the contact of the 355 problems, largest difference      | 1.3e-8, which is the rounding of the 8 decimals |
| The same, median difference                                                | 4.7e-9                                          |
| The 2000 problems, solved                                                  | 2000, of which 20 needed the continuation       |
| The example of the report, the wave speeds and states against the tables   | six digits, the printed ones                    |
| The report prints `vz = 0.438321` behind the slow fan and the solver gives | 0.438329, as the Julia package says             |

The 20 problems that Newton's method did not solve from its starts are solved by the continuation from the trivial problem. No random problem
had a compound wave in its regular solution. A search of 9700 problems with a wider range of fields and pressures found none, so the solver does not
compute that wave and refuses a problem that needs it.

## The lattice against the exact solution

The cases `compressible_mhd/ryu_jones_2a` and `compressible_mhd/torrilhon_tube` (regularized collision, `relaxation_excess` 0.0034, D2Q9 with
three components, `cfl` 0.1) run in a periodic box of N x 4 cells with a band of the left state. The steps scale with N, so that the waves cross the same fraction
of the box. The error is the mean absolute difference along the box at the last step, over the range of the exact field. The columns are the fields.

| Case           | N    | steps | density | pressure | $u_x$  | $B_y$  | $B_z$  |
| -------------- | ---- | ----- | ------- | -------- | ------ | ------ | ------ |
| ryu_jones_2a   | 128  | 375   | 0.0170  | 0.0180   | 0.0183 | 0.0213 | 0.0321 |
| ryu_jones_2a   | 256  | 750   | 0.0106  | 0.0110   | 0.0112 | 0.0134 | 0.0219 |
| ryu_jones_2a   | 512  | 1500  | 0.0071  | 0.0070   | 0.0074 | 0.0087 | 0.0149 |
| ryu_jones_2a   | 1024 | 3000  | 0.0051  | 0.0049   | 0.0055 | 0.0062 | 0.0106 |
| torrilhon_tube | 128  | 312   | 0.0132  | 0.0142   | 0.0133 | 0.0209 | 0.0180 |
| torrilhon_tube | 256  | 625   | 0.0085  | 0.0085   | 0.0080 | 0.0123 | 0.0107 |
| torrilhon_tube | 512  | 1250  | 0.0053  | 0.0051   | 0.0052 | 0.0077 | 0.0067 |
| torrilhon_tube | 1024 | 2500  | 0.0036  | 0.0033   | 0.0036 | 0.0049 | 0.0049 |

Every field falls with N at every step, by a factor between 0.6 and 0.72 for each doubling of N, so the error goes as about $N^{-0.5}$ to $N^{-0.7}$. That is the order that a
scheme has on a flow with discontinuities. A wrong reference would stop the fall at the size of its mistake, so the fall is evidence for the reference. The waves were not compared one by one.
The exponents come from four points of one run each, not from a fit with an error.

## What this does not show

- The relaxation time was not varied. The error at N = 1024 may be the numerical diffusion of the scheme at `relaxation_excess` 0.0034, and the scale of that diffusion is the quantity that a learned second moment would change.
- The error is an average along the box. The width of each shock and the oscillations behind it are not measured.
- The periodic box gives the exact solution of two interfaces. It holds only until two waves meet, which is step 4700 for `ryu_jones_2a` and step 2870 for `torrilhon_tube`.
- No problem with a compound wave or an intermediate shock was run. The Brio-Wu problem has a regular solution, and numerical schemes show its non-regular one [@Takahashi2013], so it is not a test of this reference.

---
kind: research
area: lbm
status: measured
opened: 2026-11-27
---

# The stable window of decaying compressible turbulence on D2Q9

**Status:** measured on 2026-11-27 and 2026-11-28 with the case `homogeneous_isotropic_turbulence/compressible_decay_2d` (D2Q9,
128 x 128, `F: extended`, entropic BGK with the piecewise stabilizer, $\gamma = 1.4$, Pr 0.71, one seed). The first four
scans use `G: levermore`. The cause of the waves of a few cells is isolated below, and the case now uses `G: extended`. The
runs are on the desktop (RTX 5090 host). Nothing here is 3D.

The initial state is the fourth one of [@Samtaney2001] (solenoidal velocity, uniform gas). The question is whether the lattice
carries the decay, and whether the decay forms shocklets that a learned closure can be trained on.

## What was run

| Scan      | Points | Steps | Axes                                                                                                           |
| --------- | ------ | ----- | -------------------------------------------------------------------------------------------------------------- |
| Window    | 32     | 1500  | Mt in {0.2, 0.3, 0.4, 0.5}, base temperature T0 in {0.15, 0.2, 0.25, 0.3}, box Reynolds number in {2000, 8000} |
| Viscosity | 12     | 3000  | Mt in {0.3, 0.5}, T0 in {0.2, 0.25}, box Reynolds number in {2e4, 8e4, 3.2e5}                                  |
| Collision | 16     | 1500  | collision in {regularized, recursive regularized, MRT, BGK}, Mt in {0.3, 0.5}, Re in {8000, 8e4}, T0 = 0.2     |

The box Reynolds number is $U N / \nu$ with $U = \mathrm{Ma}\,\sqrt{\gamma T_0}$ and $N = 128$. The Taylor Reynolds number of
the initial 2D field, from the one-component rms speed and the longitudinal microscale, is 5.3, 21, 53, 212 and 846 for the
box Reynolds numbers 2000, 8000, 2e4, 8e4 and 3.2e5. The paper's runs have 72 to 175 in 3D. The two are not the same
quantity.

## What was measured

1. **Divergence.** The run diverges at (Mt, T0) = (0.4, 0.3) and (0.5, 0.3) for both Reynolds numbers of the first scan. It
   diverges within 28 steps at Mt 0.5, T0 0.3. At Mt 0.5 and T0 0.25 the first scan survives at Re 2000 and 8000 (with a
   minimum temperature of 0.024 at Re 8000). The second scan diverges there at Re 2e4, 8e4 and 3.2e5, after 125, 313 and
   125 steps. Every other point of the first and second scans completes. These agree with the critical temperature of the lattice
   falling with the speed ([compressible page](../../kinetic-theory/compressible.qmd), "Two moments the lattice cannot carry"). The
   fall of the limit with the speed is not measured for D3Q27.
2. **No dependence on the viscosity at high Reynolds number.** At T0 = 0.2 the second scan gives the same Mt decay over 3000 steps
   (0.443, 0.449, 0.448 for Mt 0.3) and the same dilatation peak (6.1, 6.4, 6.5e-3) at Re 2e4, 8e4 and 3.2e5. The dissipation
   then does not come from the viscosity of the case.
3. **Waves of a few cells.** At the middle frame the share of the dilatation variance at $|k| > N/4$ is 0.84 to 0.91 at Mt 0.3
   for every Reynolds number, and 0.26 only for Mt 0.5 at Re 2000. At Re 8000 and above the dilatation fields show stripes with a
   wavelength of a few cells by step 250 to 750. At Re 2000 and Mt 0.5 the field is smooth at step 249 and has a few thin
   compressive bands (read by eye, not extracted). Stripes appear by step 749.
4. **Other collisions.** With the stabilizer removed, regularized, recursive regularized, MRT and BGK all diverge, at 25 to 108
   steps, at all 16 points. The entropic BGK with the piecewise
   stabilizer is the only collision that ran.
5. **Compression.** The fraction of cells with a dilatation below $-3$ times its rms is at most 0.013 to 0.016 for Mt 0.5
   (T0 0.15 to 0.2) and 0.003 to 0.0095 for Mt 0.3. This count is not a shocklet count. The waves of a few cells contribute to it.

## The cause of the waves of a few cells

The waves come from the energy-and-flux closure of `G` (`levermore`, the shipped default). Its one-step operator has a band of
propagating waves at $k\Delta x$ 2.1 to 2.9 that grows at low viscosity, at every temperature
([levermore_g_bulk_instability.md](levermore_g_bulk_instability.md): $\lvert\lambda\rvert$ 1.11 at T = 0.2 and $\nu$ = 0.0127 in the shipped physics).
The case has $\nu$ = 0.010 at Re 2000 and less above. The entropic stabilizer holds the growth at a finite amplitude.

The test is one swap. The closure scan runs the same 12 points with `G: levermore` and `G: extended` (the product form, which the
same note finds stable up to $T_c$ = 1/3 in 2-D):

| Mt  | Re   | cell-scale share of the dilatation, `levermore` | `extended` | Mt after 1500 steps over Mt at 0, `levermore` | `extended` |
| --- | ---- | ----------------------------------------------- | ---------- | --------------------------------------------- | ---------- |
| 0.3 | 2000 | 0.84                                            | 0.000      | 0.525                                         | 0.608      |
| 0.3 | 8000 | 0.87                                            | 0.000      | 0.510                                         | 0.744      |
| 0.3 | 8e4  | 0.88                                            | 0.000      | 0.512                                         | 0.793      |
| 0.5 | 2000 | 0.26                                            | 0.000      | 0.473                                         | 0.480      |

- The waves are absent with the product form at every stable point of the product-form window scan (share at most 0.002, except
  0.38 at Mt 0.3, T0 0.25, Re 8000, which is a run on the edge of a divergence).
- The decay now depends on the viscosity (Mt at the end falls less at higher Re). With `levermore` it does not (second finding
  above). The stabilizer was the dissipation. The rendered fields at Mt 0.3, Re 8e4 are smooth and show a few thin compressive
  bands.
- This does not settle which part of the closure is at fault, nor whether the Levermore closure of another lattice
  (the one a learned equilibrium would imitate) has the band. Only the closure of `G` was swapped, the closure of `F` is the product
  form in both.

## The cost: the window with the product form

The product form removes the waves and narrows the window, because the energy-and-flux closure with its stabilizer ran where the
product form diverges.

| Mt  | T0 = 0.15 | 0.2                         | 0.25                                                                     |
| --- | --------- | --------------------------- | ------------------------------------------------------------------------ |
| 0.3 | completes | completes                   | Re 8000 completes on the edge (share 0.38), Re 8e4 diverges at 180 steps |
| 0.4 | completes | completes                   | diverges at 47 and 50 steps                                              |
| 0.5 | completes | diverges at 59 and 67 steps | diverges at 22 and 23 steps                                              |

- **A divergence at Mt 0.5.** Run with every step recorded (T0 = 0.2, Re 8000, 67 steps): the fastest cell moves at 0.665 at step 0, a
  local Mach number of 1.25 (a Gaussian field peaks at 2.5 times its rms). The minimum temperature falls from 0.2 to 0.15 by step 20
  and to $-0.03$ at step 60, and then the energy runs away to $T < -6$ at step 65. This matches the edge of the lattice
  falling with the speed ([compressible page](../../kinetic-theory/compressible.qmd)), where a cold and fast cell has no equilibrium.
  Populations are signed from step 0 (minimum $F$ = $-0.017$ in 68 cells), which the product form allows. The divergence is
  consistent with that edge. It is not shown to be the edge: no equilibrium was solved for the failing cell.
- **Collisions with no stabilizer.** With the product form, BGK and regularized still diverge at 168 to 448 steps at Mt 0.3 and in
  under 30 steps at Mt 0.5. Recursive regularized completes one of its four points (Mt 0.3, Re 8000, share 0.002, Mt 0.887 of its
  start). So the stabilizer is still needed beyond the waves.

## What it does not show

- No shocklet was extracted. The detector of [@Samtaney2001] (isosurfaces of $\nabla^2\rho$ and a Rankine-Hugoniot check) is not
  ported. The thin compressive bands in the rendered product-form fields at Mt 0.3 are read by eye.
- The compressive share (dilatation below $-3$ rms) at the stable product-form points is 0.010 to 0.016. It is a proxy, not a
  shocklet count.
- One seed, one resolution (128 x 128), one initial-spectrum peak (k0 = 4). The share is one frame of each run.
- The 3D case (D3Q27) was stepped for 20 steps on 16 cells per side to check that it runs. It was not scanned, and its edge
  ($T_c$ = 0.2615 at rest) is lower than the 2-D one.

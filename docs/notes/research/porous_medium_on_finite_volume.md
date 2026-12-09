---
kind: research
area: finite_volume
status: measured
opened: 2026-11-14
---

# A homogenized porous medium on the finite-volume step: measurements and dead ends

Measured 2026-11-14 to 2026-11-15 (D2Q9, `testing/finite_volume_weakly_compressible_2d`, float64, CPU) while building the
medium on the finite-volume step; the method is in
[homogenized media](../../lattice-boltzmann/homogenized-media.qmd). The step carries the
pore variables, so the LBM's own variables (the extra stress $(1/\epsilon - 1)\rho u u$ in the equilibrium) were not
built on it: the equilibrium is read at 8 places (cell collide, the face states, the split flux), each
of which would need the porosity of a face.

## What was measured

All against `tests/support/porous.py` and the LBM as the yardstick.

- **A fluid at a uniform pressure at rest**, ramps 4 and 16 cells wide, 800 steps, periodic. In the LBM's
  variables (density $\approx\rho_0$, fluctuation scaled by $\epsilon$, force $p'\nabla\ln\epsilon$): the
  largest speed is $10^{-7}$ to $10^{-6}$ with the force and $10^{-5}$ to $10^{-4}$ without, no growth. In
  pore variables: $10^{-4}$ to $5\times10^{-4}$ with the force and 0.03 to 0.17 without. Both are stable; the
  pore variables leave 100 to 1000 times more, because the density they carry jumps by $\epsilon$ across a
  ramp.
- **The double shear layer in a varying medium**, $N = 64$, 500 steps, Re 200, vorticity error against
  Whitaker's model:

  |                                          | ramps 0.9 to 0.4 | $0.55 + 0.25\sin\sin$ |
  | ---------------------------------------- | ---------------- | --------------------- |
  | LBM                                      | 2.5 %            | 2.4 %                 |
  | pore variables, area and viscous sources | 3.3 %            | 3.6 %                 |
  | pore variables, area source only         | 7.5 %            | 10.2 %                |
  | pore variables, no sources               | 102 %            | 97 %                  |

- The step's response to a density gradient is exact to $10^{-4}$ in the interior and at a periodic seam
  (a probe that does not stage the boundary sees a wall there: the seam cells respond by 0.26 and 1.26).

The LBM's variables (the extra stress $(1/\epsilon - 1)\rho u u$ in the equilibrium) were not built on the
step. The equilibrium is read at 8 places (cell collide, the face states, the split flux), each of which would need the porosity of a face.

## Stage 1 to 3, as built

- **The double shear layer**, ramps 0.9 to 0.4: 6.0 % from Whitaker's model at $N = 32$ (100 lattice times,
  Re 200), 3.8 % at $N = 64$ (500, $\nu = 0.0185$). Without the viscous force: 6.9 % and 11.0 % ($N = 32$,
  ramps and $0.55 + 0.25\sin\sin$), so at this size the test of the force's wiring is the staged
  sum and its closed form, not the flow.
- **The drag.** A drag of five steps per step relaxes to its steady flow where the force at the state the step began
  from reaches $10^8$; a quadratic drag with $b v_0 / a = 3.8$ decays as its Riccati equation to $10^{-5}$; the
  Brinkman profile along layers is a fixed point to 0.14 % (the lattice step's test asks 0.3 %); Darcy's law through
  layers in series holds the mean flux to $10^{-4}$, but the local velocity carried a standing sound of the ramps'
  discrete balance, up to 10 times the Darcy flux at a force of $10^{-6}$ (before the area term was in the flux).
- **The variables.** The finite-volume solver keeps no forecast in memory and returns its live carrier, which
  holds the pore variables.

## The area term: from a source to the flux

Measured against the lattice step on the same cylinder case (48 x 48, link wall, Re 50, a body force), the area
term as a source (`rho_i T grad(eps)` by the central difference, staged with the viscous force) left a
floor: a uniform medium agrees with the clear fluid to $10^{-3}$ and with the lattice step as the two agree in a
clear fluid (1.2 %); in a smooth medium ($0.7 + 0.2\sin x\cos y$) the flow differs from the lattice step's by
3 % at a mean flow of $1.9\times10^{-2}$, 31 % at $1.9\times10^{-3}$, and the mean at $4\times10^{-4}$ is 29 % off.
A fluid at a uniform pressure at rest left $1.9\times10^{-3}$ of speed in a four-cell ramp, $3.5\times10^{-4}$ in the
smooth medium over 48 cells and, between faces, $6.7\times10^{-3}$ (walls), $1.4\times10^{-2}$ (stated state) and
$0.18$ (two outflows): the pore variables carry the background $\epsilon\rho_0$, so a face flux of
$T\rho_0\,\epsilon_{\rm rec}$ and a cell source $T\rho_0\nabla\epsilon$ must cancel in the discrete, and a
reconstruction that is not the arithmetic mean (the limited slopes, the K3 parabola, a flat ghost past an open
face) leaves $O(h^2)$ of it, and a one-sided difference at the first and the last cell of an axis is twice
what the face pressure there balances. (The second is a defect on its own: half of that difference,
`face_difference`, took the walls to $7.7\times10^{-4}$ and the outflows to $5\times10^{-2}$ before anything
else was changed.)

What worked is the cells of the stencil holding the populations per unit of fluid volume and the flux through
a face being the fluid's through its pores (`through_the_pores`). A fluid at a uniform pressure is then uniform
to the reconstruction, and a rest state is at rest to roundoff ($10^{-17}$, $0$ in a ramp) with every face and
the stencil's every reconstruction. What did not:

- **A flux weighted by $\epsilon_f$ in every moment** (the duct's kinetic equation of Gusev and Karlin), with the
  pressure of the cell at rest subtracted so that the cell takes $p\nabla\epsilon$: exact at rest, but the
  population space builds a stress $\nu\rho\mathbf w\nabla\epsilon$ over the time the face relaxes that the
  force of the model does not have (a force is staged with its second moment, $w_x F_y$, and a half step; a flux
  is not). Measured as a coefficient of the viscous force on a uniform pore velocity in a varying medium, with the
  viscous force off: $0.70$ at $\nu = 0.18$, $0.54$ at $0.046$, $0.28$ at $0.023$, $-0.15$ at $9\times10^{-3}$,
  $-0.67$ at $2.3\times10^{-3}$, $-0.84$ at $9\times10^{-4}$ (Brinkman layer 1.9 %, from 0.1 %). Only the
  conserved moments take the face's porosity now; the others the cell's, $\epsilon g + (e - \epsilon)P(g) -
  e\,g_{\rm rest}$ for the flux populations $g$, the face porosity $e$ and the projection $P$ on the mass and
  momentum.
- **The source kept, a correction of the flux added** (the face mass over the mean density of its cells, less the
  mean porosity, times the rest flux of the cell): 25 to 35 times better in smooth media and a four-cell ramp,
  not at all at the plateau of a wide ramp (the face's mass and its pressure flux differ there by 6 % of the
  excess: the limiter clips the populations differently), nothing at the faces of an outflow. A face pass run again
  on the fluid at rest at unit density, to read the correction off its flux: no better than the source alone, since
  the staged force is baked into the cells' bar-plus populations and the face states carry its effect, which
  a rest state has not.
- **A source with the flux of the cells' rest state calibrated once**: the step's time step is adaptive
  and the correction is a function of it.

## Darcy flux at an inlet

`inlet` with `mass: free` states the superficial velocity alone and takes the mass of the cell beside it
(`fixed_velocity`). Through 16 cells of $\epsilon = 0.5$ with the drag law ($K = 28$ cells squared, Ma 0.02, Re 10) the
flux is the stated one at every cell to 1 % after 300 lattice times (the first cell to $4\times10^{-4}$) and the
pressure gradient is Darcy's to 1 % (0.99, 0.99 over the interior). A tight medium converges slowly (the pressure
diffuses by $D = c_s^2 K/\nu$): the first run, $K = 0.9$, had a flux of 0.79 to 0.99 of the stated one at 900 lattice
times, a transient and not a loss (the density rising, the gradient 0.93 then 0.96 of Darcy's); with no drag law the
flux is the stated one at every cell to the digit.

## Not measured

The acoustic pulse through a porosity step, the stability at low viscosity and at small porosity (the density is
$\epsilon\rho_0$, so a cell of vanishing porosity is a vacuum to the step), and the semi-Lagrangian transport.

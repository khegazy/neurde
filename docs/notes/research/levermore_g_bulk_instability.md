---
kind: research
area: lbm
status: closed
opened: 2026-10-21
---

# Cell-scale waves of the compressible LBM: the closure pair, its stability edge, and the lattice

**Status:** closed. Characterized 2026-10-21, closed 2026-10-22 (D2Q9, `compressible_fluids`, float64). The shipped
default (`G: levermore`, energy and flux) is unchanged. A maximum-entropy `G` that also fixes the flux of the
energy flux $R$ (prototyped as `constraints: flux_tensor`) was measured in a flow, on a shifted lattice and
behind a per-cell switch, and removed: [why](#the-r-carrying-closure-in-a-flow-and-why-it-was-dropped).
Walls are not involved: everything here grows in an obstacle-free periodic box.

## What was seen

A closed box at Re >= 60 between isothermal walls grew a y-uniform short-wave mode (the sign
alternates every 3 to 5 cells) at shift 0, with the old link wall and, later and weaker, with
the Grad ghost wall. A periodic box with no wall (`testing/minimal_compressible`) shows the
same growth, so the wall was a trigger, not the cause. It is present at `c9df6b7cf` (checked on
seven detached worktrees back to it), so it is not a recent regression, and the one-population
shallow-water physics on the same operator is stable at Re 1000.

## The tool

The one-step operator of the double-population BGK step about a uniform state is
`M(k) = S(k) [(1 - omega) I + omega J]`: `S` the stream's phases `exp(-i k . c)`, `J = dEq/dm A`
the equilibrium response to the conserved moments (rank 4 in 2-D), `omega = 1 / (1/2 + nu / T)`.
Its spectral radius over wavevectors is the growth factor per step. Three implementations agree
where they overlap: the solver (perturb the 36 populations of one mode, take a step, project
back), the product-form closures in closed form for any odd-node tensor lattice, and the
maximum-entropy closures at their rest distribution (response `diag(f0) phi^T (phi diag(f0)
phi^T)^-1`). The solver's `extended` operator is reproduced to 1 to 2 % (1.332, 1.515, 1.774
against 1.324, 1.485, 1.766 at T = 0.36, 0.39, 0.45), the R-carrying max-entropy one to 1 %
(1.454 against 1.455 at T = 0.45), and a seeded-noise rollout of the solver shows the same
edge (below). The tools are in a probe that is not part of the repository. Limits of the symbol: Pr = 1, no correction terms (the solver adds the anomaly,
Prandtl and energy-flux terms; zeroing them moves |lambda| by under 0.5 % at rest), a uniform
state, and for a shift only the common damping of the interpolation.

## The three closures of `G`

| `G` closure                                                                     | what its equilibrium fixes                                 | what the one-step operator at rest does                                                                                                                                                       |
| ------------------------------------------------------------------------------- | ---------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `levermore` (default, Tran et al. 2022)                                         | energy, energy flux                                        | a band of propagating waves at $k\Delta x$ 2.1 to 2.9 grows at every T from 0.2 to 0.5 for $\nu \lesssim 0.013$: $\lvert\lambda\rvert$ 1.11, 1.19, 1.32 at T = 0.2, 1/3, 0.5 ($\nu$ = 0.0037) |
| `levermore` with $R$ also fixed (prototype `constraints: flux_tensor`, removed) | also the flux of the energy flux $R$ ([Saadat2021] Eq. 38) | every eigenvalue on the unit circle for T up to the edge below, at rest; no energy-flux defect (conduction exact); positive where realizable                                                  |
| `extended` (Saadat 2021 product form)                                           | every moment of the nodes                                  | the same, with a closed-form edge; signed populations where the gas is cold and fast                                                                                                          |

The shipped closure leaves $R$ to the entropy: $R_{xx} = 2pC_vT$ where the gas has $2pC_pT$
(the conduction deficit of `compressible.qmd`). At rest the two $G$ closures agree on the energy
and its flux and differ in $R$ and in the fourth moment. The physics' explicit R compensation
does not cure the band (it is a population relaxed after the collision; zeroing it moves
$\lvert\lambda\rvert$ from 1.2143 to 1.2137).

## The edge, in closed form

With $\omega \to 2$, the product-form closures at rest are stable up to

$$
T_c = 1 - \frac{1}{\sqrt{1 + C_v / D}} = 1 - \sqrt{1 - T^*},\qquad T^* = \frac{1}{1 + D(\gamma - 1)},
$$

with $C_v = 1/(\gamma-1)$ ($R = 1$), $D$ the dimension and $T^*$ the temperature at which the rest
node of $G$ reaches zero. Equivalently $C_v(1-T)^2 = D\,T\,(2-T)$, against $C_v(1-T) = D\,T$
for positivity. The instability is a real pair $(\lambda, 1/\lambda)$ that leaves the unit circle
through $\lambda = -1$ at $k = (\pi, k_y)$ (a collision of two eigenvalues on the circle).

- **D = 1 is exact.** At $k = \pi$ with $\omega = 2$ the characteristic polynomial factors as
  $(\lambda-1)(\lambda+1)\,Q(\lambda)$ with $Q/\lambda^2 = C_v z^2 + 8(C_v+1)T z + 16(C_v+1)T^2$,
  $z = \lambda + 1/\lambda - 2$. The eigenvalues are on the circle iff $-4 \le z \le 0$, so the
  edge is $z = -4$: $T_c = C_v/(s(s+1))$, $s = \sqrt{C_v+1}$, which is $1 - 1/\sqrt{C_v+1}$.
  Above it the pair is real, $1.0935$ at 0.2 % over for every $\gamma$.
- **D = 2 and 3 are numerical, to 5 digits in 2-D.** The 2-D edge at $\nu = 10^{-9}$ against the
  formula: 0.46554 (0.46548), 0.333333 (0.333333), 0.24409 (0.24407), 0.183504 (0.183503),
  0.105579 (0.105573) for $\gamma$ = 1.2, 1.4, 5/3, 2, 3. D3Q27 at 3 % under, at and 3 % over
  (wavevectors $(\pi, k_y, k_z)$ on a 31-point grid): $\lvert\lambda\rvert$ = 1, 1, 1.13 for
  $\gamma = 1.4$, 1, 1, 1.17 for 5/3, 1, 1, 1.19 for 2. The formula is conjectured, not proved,
  for $D \ge 2$.
- **The solver agrees.** A seeded white noise of 1e-9 in a 48 x 8 box at rest with $\gamma = 1.4$
  ($T_c = 1/3$): the product form decays by 0.34 at T = 0.32 and grows by 3e6 at T = 0.345
  (`tests/physics/compressible_fluids/test_cell_scale_stability.py`).

| $T_c$ (D = 1, 2, 3) | $\gamma$ = 1.2 | 1.4    | 5/3    | 2      | 3      |
| ------------------- | -------------- | ------ | ------ | ------ | ------ |
| D = 1               | 0.5918         | 0.4655 | 0.3675 | 0.2929 | 0.1835 |
| D = 2               | 0.4655         | 0.3333 | 0.2441 | 0.1835 | 0.1056 |
| D = 3               | 0.3876         | 0.2615 | 0.1835 | 0.1340 | 0.0742 |

The edge falls with $\gamma$ (a gas with fewer internal degrees of freedom has the narrower
range) and with dimension. The `sod/subsonic` cases ($\gamma = 2$, T = 0.35) are past it in 2-D
(and past the positivity limit $T^* = 1/3$); at $\gamma = 1.4$ the shelf's $T = 0.2$ is inside.
The earlier rule in `compressible.qmd` ("valid below $0.85\,T^*$") came from checking only the
checkerboard $(\pi, \pi)$; the first mode to leave the circle is at $k_x = \pi$ with $k_y$ of
about 0.4 to 0.7 $\pi$, and it is at $T_c < 0.85\,T^*$ in every case above.

## Viscosity and the other closures (D2Q9, $\gamma = 1.4$, Pr = 1, no correction terms)

First $T$ above which a wavevector has $\lvert\lambda\rvert > 1 + 10^{-9}$ on a 25 x 25 grid:

| $\nu$         | product F + product G | product F + max-entropy G with R | product F + energy-and-flux G |
| ------------- | --------------------- | -------------------------------- | ----------------------------- |
| $\le 10^{-3}$ | 0.333                 | 0.238                            | unstable at every T           |
| 0.0037        | 0.334                 | 0.334                            | unstable at every T           |
| 0.0127        | 0.336                 | 0.375                            | unstable at every T           |
| 0.03          | 0.347                 | 0.387                            | unstable at every T           |
| 0.1           | 0.430                 | 0.464                            | 0.03                          |
| 0.3           | 0.466                 | 0.466                            | 0.105                         |

The product form's edge is the closed form until $\nu$ is large; the R-carrying max-entropy
closure has a weak band (0.5 to 1.7 % per step) at $\nu \lesssim 10^{-3}$ and $T \gtrsim 0.25$,
which the viscosity removes by 0.004. The energy-and-flux column is Tran's closure without the
physics' compensation; the shipped physics measures 1.11 at T = 0.2 and $\nu$ = 0.0127 with it.

## Which lattice (and why larger is not simply better)

The product-form family on an $n$-node axis ($0, \pm1, \dots, \pm m$, $n = 2m+1$) matches every
moment up to order $2m$. For $n \ge 5$ that is not a one-sided bound but a **window**
(rest populations are also negative below $T \approx 0.34$ for $n = 5$ and 0.37 for $n = 7$):

| lattice ($\gamma$ = 1.4, $\nu \to 0$) | stable T     | T where populations $\ge 0$ |
| ------------------------------------- | ------------ | --------------------------- |
| D1Q3                                  | [0.02, 0.47] | [0.02, 0.71]                |
| D1Q5                                  | [0.50, 0.70] | [0.34, 1.04]                |
| D1Q7                                  | [0.58, 0.90] | [0.37, 1.34]                |
| D2Q9                                  | [0.04, 0.33] |                             |
| D2Q25                                 | [0.52, 0.59] |                             |
| D2Q49                                 | [0.67, 0.77] |                             |

In 2-D the windows narrow and move to higher T with the lattice (D2Q49's contains its lattice
temperature 0.698); at $\gamma = 5/3$ D2Q25 has no stable T at $\nu \to 0$ and [0.34, 0.58] at
$\nu = 0.05$. Viscosity widens every window (D2Q25: [0.34, 0.64] at $\nu$ = 0.05; D2Q49:
[0.49, 0.84] at 0.0127). A max-entropy closure that fixes only the second-order moments on D2Q25
is worse, not better, than on D2Q9 (critical T 0.126 against 0.238 at $\nu = 10^{-5}$): a larger
lattice does not enlarge the stable range by itself, because the closure must also match the
higher moments the larger lattice carries. Whether a closure fixing more moments widens the
D2Q25 and D2Q49 windows is not measured, and there is no closed form for $n \ge 5$.

## On a shifted lattice, about a flow

Linearized about a uniform lab flow $u$ on a lattice shifted by $s$, the equilibrium sees
$v = u - s$, and the fractional shift multiplies every population's stream by
$g(k) = \prod_a[(1-\alpha_a) + \alpha_a e^{-ik_a}]$ ($\alpha$ the fractional part; $\lvert g\rvert$ is
0.1 at $k = \pi$ for $\alpha = 0.55$). Without the shift ($s = 0$) the product form is unstable
at every T for $v \ge 0.1$ at $\nu \to 0$ and $T_c$ falls from 0.34 to 0.24, 0.08 for $v$ = 0, 0.1,
0.2 at $\nu = 0.0127$. With $s = 0.55$ and $\nu$ = 0.0127 the map is stable at the shipped
cylinder's freestream ($u$ = 0.95, T = 0.2) up to T = 0.2, at $u$ = 0.4 to 0.6 up to T = 0.33,
at $u$ = 0 only up to 0.2, and almost nowhere at $\nu = 10^{-4}$. The supersonic cases therefore rely
on the stabilizer (Tran's own account: the correction coefficient "almost appears in the
whole computational domain" at Re 10^6 to 10^7), not on a stable operator. This map is not
validated against a solver rollout.

## Two modes, one trade-off: how much of R the lattice carries

The closures differ in the target of $R$ (the flux of the energy flux): the energy-and-flux
closure leaves it at $\kappa = 1/\gamma$ of the gas's value ($R_{xx} = 2pC_vT$ against
$2pC_pT$), the full closure at $\kappa = 1$. Constraining a fraction $\kappa$ of $R$ in between
(`kappa_scan.py`, D2Q9, product $F$, Pr = 1, no correction terms) shows two different modes at the
two ends:

- **Band A**, propagating at $k\Delta x$ 2.1 to 2.9: grows when $\kappa$ is too small (it is the
  shipped closure's band; viscosity damps it).
- **Mode B**, the checkerboard $(\pi, \pi)$ and its neighbours on $k_x = \pi$: grows when $\kappa$ is too
  large and $T$ is past $T_c$; **viscosity does not damp it** (|lambda| 1.975 at $\gamma = 2$,
  $T = 0.35$, $\nu = 0.105$, in the solver and in the symbol).

There is a window of stable $\kappa$ between them. Selected rows (stable $\kappa$, out of 11 values
from $1/\gamma$ to 1):

| $\gamma$ | $\nu$  | T = 0.10 | 0.15   | 0.20      | 0.25      | 0.30      | 0.35      | 0.40      |
| -------- | ------ | -------- | ------ | --------- | --------- | --------- | --------- | --------- |
| 2        | 0.001  | 0.75-1   | 0.80-1 | none      | none      | none      | none      | none      |
| 2        | 0.0037 | 0.70-1   | 0.70-1 | 0.75-0.95 | none      | none      | none      | none      |
| 2        | 0.0127 | all      | 0.60-1 | 0.65-1    | 0.70-0.90 | none      | none      | none      |
| 2        | 0.105  | all      | all    | all       | all       | 0.50-0.95 | 0.50-0.85 | 0.60-0.75 |
| 1.4      | 0.0037 | 0.77-1   | 0.80-1 | 0.80-1    | 0.80-1    | 0.83-1    | none      | 0.94 only |
| 1.4      | 0.0127 | 0.71-1   | 0.71-1 | 0.74-1    | 0.77-1    | 0.77-1    | 0.77-1    | 0.80-0.94 |

The shipped closure ($\kappa = 1/\gamma$) survives the `sod/subsonic` shear box
($\gamma = 2$, T = 0.35, $\nu = 0.105$) because the viscosity damps band A there, and the full
closure fails because nothing damps mode B: that is why switching the preset moved 25 tests.
Where no $\kappa$ is stable (small $\nu$ with T past about 0.2 at $\gamma = 2$) neither closure
family is, and the stabilizer carries the run.

**The real `sod/subsonic` tube is unaffected** (GPU, 1000 steps, against the exact Riemann
solution; its states have $T \le 0.2$): L1 of the density 5.13e-3 (energy and flux), 5.57e-3
(`flux_tensor` prototype), 5.13e-3 (`extended`), of the temperature 6.62e-3, 6.71e-3, 6.63e-3; all finite.

A fixed $\kappa$ of about 0.85 to 0.9 lies in the window for every row above where a window exists
at $\gamma = 1.4$, and 0.85 for $\gamma = 2$ below T = 0.35. The conduction does not depend on
$\kappa$ when the physics' R compensation is on, by construction: it is built from the defect the
equilibrium leaves, $(1-\kappa)$ of the gas's $R$ (zero at $\kappa = 1$), and the entropy-mode
test passes at the two ends ($\kappa = 1/\gamma$ and 1), not yet at an intermediate $\kappa$. A
$\kappa < 1$ closure would then be a choice of the equilibrium's response, not of the physics. Untested: a
partial-$\kappa$ closure in the solver (conduction, the one-step operator with the compensation,
Sod, the cylinder), and a $\kappa$ chosen per cell from $T$, $\gamma$ and the local $\nu$.

## A closure from one entropy: no edge, a different gas

The test of whether the gap between $T_c$ and the realizability limit $T^*$ is a modelling error:
build the closure the continuum theory gives, from a single convex entropy of the pair.
With the internal-energy split ($G$ the non-translational energy, $\nu_\mathrm{int} = 2C_v - D$ internal
degrees of freedom) the node entropy is $h(F, G) = (1 + \nu/2)\,F\ln F - (\nu/2)\,F\ln G$ (the
Gibbs entropy of the internal energy at mean $G/F$; its Hessian has determinant $\nu/(2G^2) > 0$).
Maximizing it under mass, momentum and total energy gives $F_i = A\exp(\mathbf b\cdot\mathbf c -
c^2/2T')$, $G_i = (\nu/2)\,T'F_i$.

- **It has no dynamic edge.** Its equilibrium Jacobian is $J = H^{-1}A^T(AH^{-1}A^T)^{-1}A$, a projector
  self-adjoint in the node-block Hessian $H$; streaming is a diagonal phase and so unitary in any
  node-block metric, so $\lvert\lambda\rvert \le 1$ for every $k$ and every $\omega \le 2$ wherever the populations are
  positive. Checked numerically ($\gamma$ = 1.4): $\lvert\lambda\rvert$ = 1.000000 at $\omega = 2$ for
  $T'$ from 0.1 to 1.5 on D2Q9, D2Q25 and D2Q49.
- **It models a different gas.** The energy constraint ties $F$'s second moment to the energy through the
  lattice's own kinetic energy $\tfrac12\sum c^2F$, which is not the gas's. Against the ideal gas
  ($P/\rho T$ and the kurtosis $\langle c^4\rangle/3T^2$, $T$ from the total energy):

| lattice | best $\lvert P/\rho T - 1\rvert$ (at T) | T with $\lvert P\,\mathrm{err}\rvert < 1$ % ($\gamma$ = 5/3, 1.4, 1.2) |
| ------- | --------------------------------------- | ---------------------------------------------------------------------- |
| D2Q9    | 2.6 % to 6.0 % (T = 0.33)               | none                                                                   |
| D2Q25   | 0.15 % to 0.35 % (T = 0.50)             | [0.34, 0.76], [0.38, 0.68], [0.40, 0.64]                               |
| D2Q49   | 0.01 % to 0.02 % (T = 0.66)             | [0.34, 1.43], [0.38, 1.27], [0.40, 1.21]                               |

So the unconditionally stable closure reproduces an ideal gas to 1 % only on a lattice of five nodes per
axis or more, and then only in a window around the lattice's own temperature. D2Q9 has no such window.

- **The product-form $F$ is the same family.** $F_i \propto (1-T)^{\#\{c_a=0\}}(T/2)^{\#\{c_a\ne0\}}
  = \exp(|c|^2 \ln\frac{T}{2(1-T)})$, the entropic state at the multiplier temperature $T'(T) = 1 /
  (2\ln(2(1-T)/T))$ (0.3607 at $T = 1/3$). It differs from the entropic pair in how that multiplier is
  fixed: by the gas's temperature (so $P = \rho T$ exactly), not by the energy balance through
  the lattice's kinetic energy. The total-energy split drops the tie between $F$'s second moment and the
  energy ($G$ alone carries $2\rho E$) and imposes the equation of state instead; nothing then makes
  the equilibrium Jacobian self-adjoint, so there is no unconditional contraction.
- **The moment-matched windows sit where the entropic gas is accurate.** The product form's stable window
  is [0.52, 0.59] on D2Q25 and [0.67, 0.77] on D2Q49 (above), against accuracy windows centred at 0.50 and 0.66.
  An observation; the D2Q9 stable range [0.04, 0.33] has no such partner.

The two families are incompatible on D2Q9: the entropic one is stable at every $T$ and wrong by at least
2.6 % in the pressure; the moment-matched one has the right equation of state and an edge at $T_c$. This is a
statement about these two families, not a proof that no closure has both. The mechanism above
(the dropped energy tie) is the proposed explanation, not derived beyond the Jacobian argument.

## The shift sets a cold-side floor for any positive R-carrying closure

The prototype (`constraints: flux_tensor`) did not converge in 49 % of the cells of the `sod/subsonic` tube (50 Newton
iterations, residual 3e-4; the shipped closure converges in one iteration in every cell). The stabilizer
log (`lbm.stability`, `lbm.levermore`) showed it. It is not a bad solve: the problem has no solution.

On a lattice shifted by $s$ the nodes have lab velocities $c + s$. A gas at rest (mean lab velocity 0)
with non-negative populations has, per axis, a second moment of at least $s(1-s)$ (weight $s$ on the node at
$s-1$, $1-s$ on the node at $s$: mean 0, second moment $s(1-s)^2 + (1-s)s^2 = s(1-s)$). The R
constraint asks for $R_{xx}/\sum G = \gamma T$, so it is infeasible when

$$
\gamma T < s(1-s)\qquad\text{(at rest).}
$$

In a flow this is not the condition: $G$'s mean lab velocity is its energy flux over its energy,
$q/\sum G = u\,(E + T)/E$, not $u$, and its second-moment target includes the flow, so feasibility is
a small convex problem (the six moments against the cone of the nine nodes) with no closed form
derived here.

**Unconverged cells are unrealizable, not under-iterated.** Ten times the iterations (50 to 500) on the
same cases, 30 steps each, leave the converged share exactly where it was: `ibm/thermal_couette` 0.858
(residual 3e-2), `motion/box_piston` 0.948 (4e-2), `sod/subsonic` 0.503 (3e-4). The stuck cells spend all of
the iterations and the residual does not move. `box_piston` has no shift, so its 5 % is not the cold floor of
the shift: it is a flow-state infeasibility.

That matches every cold-start solve measured: at $s = 0.057$ the state $\rho = 2$, $T = 0.025$ ($\gamma = 2$:
$0.05 < 0.0538$) does not converge and every warmer one does; at $s = 0.55$ ($0.2475$) $T \le 0.1$ does not
and $T \ge 0.2$ does. The product-form $F$ has the same floor in its own variable ($T \ge |v|(1-|v|)$ with
$v = u - s$) and answers it with negative populations (the freestream $F$ of the Mach-1.8 cylinder is
$-0.02$ at $v = 0.4$, $T = 0.2$); the shipped $G$ avoids it by leaving $R$ free. So the shift, the
one parameter allowed to be tuned, is also a lower bound on the temperature a positive $R$-carrying closure can
represent: on the supersonic cylinder ($s = 0.55$, $\gamma = 1.4$) any cell colder than 0.177 is infeasible,
and the wake and the expansion are colder.

## The shelf, both closures (2026-10-22, prototype)

The 26 shelf cases that close `G` with `levermore`, on the GPU, one at a time: the shipped closure at its
horizon, `constraints: flux_tensor` for 100 steps, and `flux_tensor` at the horizon wherever the short run
converged. Per run: whether it finishes finite, the run's temperature range, the Newton convergence
fraction (`lbm.levermore`) and the stabilizer's activity (`lbm.stability`: share of cells above the
first tolerance, `active`, averaged over the run). The survey scripts and the results are in
a probe that is not part of the repository.

- **Shipped closure.** 22 complete; 3 stop non-finite (`engines/scramjet` at step 308, `ibm/cylinder_ma2` at 73 of a
  300-step cap, `motion/projectile_tube` at 27); `cylinder_synthetic_pretrain` is not a plain simulation. The
  stabilizer is active in 15 to 74 % of the cells on average in the thermal Couette cases (59 %, 74 %), the box
  piston (43 %), `control_steady_stop` (82 %), the Mach-1.8 cylinders (15 %), against under 2 % in the LODI, Li and
  conduction cases.
- **Two of the three run since 2026-11-25.** `motion/projectile_tube` completes its 800 steps after the ghost
  wall settles only what its cell can (`settleable_fraction`). `ibm/cylinder_ma2` completes 3000 steps at paper
  resolution with a reference temperature of 0.15 in place of 0.2 (Cd 1.55, Δshock/D 0.745, _measured_, GPU). Only
  `engines/scramjet` still stops: it stops at steps 219 to 237 for every temperature (0.1, 0.15) and shift tried,
  against 308 at 0.2.
- **`flux_tensor` is feasible where the lattice is unshifted.** Of the 16 cases whose short run converged, all 16
  finish their full horizon. The stabilizer does less in five of them (`active`, shipped -> R): `box_piston`
  0.43 -> 0.21, `control_steady_stop` 0.82 -> 0.22, `cylinder_radius_ramp` 0.24 -> 0.094,
  `cylinder_link_wall` 0.018 -> 0.010, `cylinder_stationary` 0.018 -> 0.009; the largest departure in
  `box_piston` falls from 55 to 0.9. It is unchanged in the thermal Couette pair (0.59, 0.74), `cylinder_expand` (0.19)
  and the cases that barely needed it.
- **It fails where the shift puts a floor under the temperature.** `flow_around_objects/cylinder`, `cylinder_mesh`,
  `ibm/cylinder_mesh`, `ibm/cylinder_ma2`, `engines/scramjet` and `motion/projectile_tube` (shifts 0.2 to 0.6) stop
  non-finite after 25 to 81 steps with 4 to 78 % of the cells converged; the floor $s(1-s)/\gamma$ is 0.11 to 0.18 and
  the cases have colder cells. `sod/subsonic` and `sod/transonic` complete 100 steps with half of the cells unconverged
  (the cold half, floor 0.027 and 0.171 against T = 0.025 and 0.142).
- **Not explained by the rest-state floor.** The thermal Couette pair converges 86 and 90 % of its cells with `flux_tensor`
  (shift 0.344, Tmin above the rest floor 0.161), and `box_piston` 97 % (shift 0, T up to 0.36): feasibility in a flow,
  $\gamma T$ against $|u - s|(1 - |u - s|)$, is derived but not tested, and the hot side is untested.

So carrying R is usable on 16 of the 25 runnable cases and cuts the stabilizer's work in five; the shifted
supersonic cases need the closure to stay feasible, which only a realizability-driven choice of constraints
provides (below).

## The stabilizer's own measure had a sign error (fixed 2026-10-22)

`Piecewise` thresholded $\epsilon = \langle \lvert F - F^{eq}\rvert / F^{eq}\rangle$ with the denominator kept signed, so a
negative equilibrium population contributed a negative term. The logging above showed it as a negative `eps_mean`
(`flow_around_objects/cylinder`: $-0.003$). Cells with negative equilibrium populations are the cold or fast cells of a
shifted lattice (the freestream of the Mach-1.8 cylinder has them everywhere), so the stabilizer read the least realizable
cells as the quietest and left them on the plain collision. It now uses $\lvert F - F^{eq}\rvert / \lvert F^{eq}\rvert$.

Effect on the shipped closure, GPU, same cases: the share of cells it counts as active rises from 0.15 to 0.46
(`flow_around_objects/cylinder`), 0.15 to 0.47 (`cylinder_mesh`), 0.33 to 0.70 (`ibm/cylinder_mesh`), 0.07 to 0.11
(`sod/transonic`) and does not move where the equilibrium is positive (`motion/box_piston`: 0.427 both); every case
finishes or stops as before (`engines/scramjet` 308 -> 321 steps, `ibm/cylinder_ma2` 73 -> 77,
`motion/projectile_tube` 27 -> 40). On the Mach-1.8 cylinder the final density differs by 1.5 % in L2, its peak
goes from 4.30 to 4.23, the bow shock stays where it was (x = 145) and the reverse flow in the wake weakens (minimum
$u_x$ from $-0.084$ to $-0.056$): the stabilizer now dissipates where the lattice cannot be positive. Numbers in these
docs measured on a shifted lattice before this date used the old measure.

## The R-carrying closure in a flow, and why it was dropped

The prototype was a maximum-entropy `G` with multipliers for $\{1, c_a, c_a c_b\}$ (six in 2-D) and targets
$2E$, $2u_a(E + RT)$ and $R_{ab}/\rho = 2[(E + RT)(u_a u_b + RT\delta_{ab}) + RT u_a u_b]$ ([Saadat2021] Eq. 38),
selected by `constraints: flux_tensor` on `levermore` (default `flux`). It was removed on 2026-10-22; the patch is
in a probe that is not part of the repository. What it bought and cost, all on
the GPU against the exact Riemann solution unless stated:

**Where it wins: slow flow, where the shipped closure's band is the error.** `sod/subsonic` with $\gamma = 1.4$,
$\mu = 0.01$, $\rho$ 1 and 0.8 at $T = 0.2$ on both sides, unshifted, 1000 steps. The shipped closure fills the
whole wave region with cell-scale noise (density total variation 300 to 800 times the exact one; relative L1 of
$\rho$ 1.2e-2 at $t$ = 500, 3.2e-2 at 1000). The R-carrying closure is clean (total variation 1.15; L1 1.8e-4 and
2.1e-4) and the product form (`extended`) agrees with it to 0.3 %.

**Where it fails: a moving gas, for two different reasons.** Check each plateau of a strong-jump tube for both:

| owner                        | state                                                                               | symbol $\lvert\lambda\rvert$ | solver, per step | `G` realizable (LP margin) |
| ---------------------------- | ----------------------------------------------------------------------------------- | ---------------------------- | ---------------- | -------------------------- |
| linear instability           | $\gamma = 1.4$ post-shock plateau, $\rho$ 0.266, $u$ 0.415, $T$ 0.228, $\nu$ 0.0376 | 1.27                         | 1.21             | yes (+0.007)               |
| unrealizable $G$             | $\gamma = 2$ shocked gas, $\rho$ 2.56, $u$ 0.06, $T$ 0.032                          | 1.000                        | 1.065            | no (-0.0074)               |
| unrealizable, not the killer | $\gamma = 1.4$ fan-to-contact plateau, $u$ 0.415, $T$ 0.142                         | 1.04                         | 1.0005           | no (-0.013)                |

The solver column is the growth of a 1e-9 seed in a periodic box at that state (`extended` and the R-carrying
closure agree to 1 %: one operator; the shipped closure decays at every one of these states, 0.24 and 0.07 over
the run). The same states at rest, or at $u \le 0.3$, decay. The symbol about a flow follows the solver in onset and
rate to 5 to 15 % (it overestimates; Pr = 1 and no correction terms: 1.62 against 1.41 at $T = 0.3$, 1.47 against
1.38 at $\rho = 1$) and cannot see the second owner, which is positivity. $G$'s mean velocity is $u(E + T)/E$, about
$2u$ when cold, so a slow cold gas asks of $G$ a speed the three nodes per axis do not hold; the margin is the
largest $t$ with $G_i \ge t\sum G$ under the six moments (a linear program, small violations are survived: the same
state at $u$ = 0.04 has margin -0.0019 and is stable). The unconverged share of a run (1 to 1.8 % of the cells at
$\gamma = 1.4$) is the third row, whose width grows with the wave.

**The edge in a flow.** The instability is a mode at $k_x \approx 0.67\pi$ along the flow. D1Q3 along the flow
equals D2Q9 at $k_y = 0$ exactly; the 2-D edge is lower at small $v$ (a $k_x = \pi$, $k_y \ne 0$ mode) and joins the
D1 edge for $v \gtrsim 0.4$. The critical temperature falls with the lattice-frame speed $v = u - s$ and depends on
$\nu$ by a few per cent ($\nu \to 0$; $v$ = 0, 0.1, 0.2, 0.3, 0.4):

| $T_c(v)$       | 0     | 0.1   | 0.2   | 0.3   | 0.4   |
| -------------- | ----- | ----- | ----- | ----- | ----- |
| $\gamma$ = 1.4 | 0.465 | 0.385 | 0.309 | 0.237 | 0.171 |
| $\gamma$ = 2   | 0.293 | 0.255 | 0.214 | 0.173 | 0.136 |

No closed form: the critical $k$ is interior, so the rest-state factorization does not apply (a symbolic derivation
was not attempted). The positive closure's usable window at speed $v$ runs from $\max(v(1-v),\ T_G)$ ($F$'s own
positivity floor binds first; $T_G$ the realizability bound of $G$) up to $T_c(v)$, and it closes at $v \approx 0.35$
($\gamma = 1.4$) and $\approx 0.30$ ($\gamma$ = 5/3 and 2): beyond it no temperature works. The window is in $v = u - s$,
because three nodes per axis fix $c^3 = c$ and with it the fourth moment the gas's $R$ needs once it moves: the
lattice is not Galilean invariant, and the closure inherits that.

**Two remedies, both measured, neither buys accuracy** (strong-jump tube: $\rho$ 1 and 0.125, $T$ 0.2 and 0.16,
$\gamma = 1.4$, $\mu = 0.01$, 1000 steps, relative L1 of $\rho$ at $t$ = 500 and 1000):

| closure                                                    | unshifted                                 | shift 0.2                                                                                |
| ---------------------------------------------------------- | ----------------------------------------- | ---------------------------------------------------------------------------------------- |
| shipped                                                    | 1.4e-3, 5.1e-3; some noise at the fan     | 1.8e-3, 2.3e-3; clean (total variation 1.007)                                            |
| R-carrying, plain                                          | non-finite at step 71                     | 9.5e-3, 1.9e-2; contact 160 to 206 cells wide (30 to 43), 9.6 % of the cells unconverged |
| R-carrying where realizable (Newton converged)             | non-finite at step 47                     | not run                                                                                  |
| R-carrying where realizable and stable in the symbol table | completes: 4.0e-3, 6.8e-3, overshoot +5 % | not run                                                                                  |

- **A per-cell switch** to the shipped closure where the cell's own frozen state is outside the window (Newton
  converged, and every corner of the table cell around $(\max\lvert u_a\rvert, T, \mu/\rho)$ has
  $\lvert\lambda\rvert \le 1 + 10^{-6}$) removes the blow-up, so both tests are needed, but it rings more than the
  shipped closure. A rarefaction fan runs its $(v, T)$ path along $T_c(v)$, so the mask alternates cell by cell
  there (66 % of the cells between x 1290 and 1355 at $t$ = 500), two different equilibria on neighbouring cells shed
  ripples, and the mean $\lvert\delta^2\rho\rvert$ is 6 to 7 times the shipped closure's (34 times in the part of
  the fan that stays R-carrying, which is only neutrally stable). At $t$ = 500 the R-carrying closure ended up
  used only in the quiescent regions, so the switch bought nothing in the waves. Hysteresis or a blend width would
  fix the chatter and be a tuned constant.
- **A shift** that puts every wave state inside the window ($s$ = 0.2: $\lvert v \rvert \le 0.2$ in the tube, cold
  floor $s(1-s)/\gamma = 0.114$ below $T$) cures the instability and leaves the realizability failure: a tenth of the
  cells stay unconverged and a third of the error sits on plateaus.

**Not measured.** The one place the closure could still pay is low speed, small $\nu$, unshifted (the thermal
Couette walls at Re 4193, where the shipped band sits at $\lvert\lambda\rvert$ 1.0 to 1.1 and the stabilizer carries
the run); nobody ran it with the prototype. On the shelf it halved the stabilizer's activity in five unshifted cases
(table above), with no accuracy measured. The stabilizer's activity in the wiggle zone of the strong-jump run was not
recorded.

**Tools** (git-ignored, in a probe that is not part of the repository): the symbol about a flow against
solver growth, solver noise growth in a uniform flow, the realizability
program, the usable window, a stability table and the
per-cell switch through the real app.

## Decisions and open items

1. **The R-carrying closure: dropped.** It is stable and conducts exactly for $T \le T_c$ at rest, and in slow flow
   it removes the band the shipped closure grows. It does not survive a moving gas on an unshifted D2Q9 (window
   closes at $\lvert u - s\rvert \approx 0.3$), a switch to the shipped closure chatters along the edge, and the
   shift that keeps the tube in the window is less accurate than the shipped closure on its own. A fixed partial
   $\kappa$ (above) is a tuned constant and was not pursued. What would fix the root is a frame that follows the
   local flow, not a local shift rebuilt inside the LBM.
2. **Shipped cases exposed.** `ibm/thermal_couette_link_wall` (Re 4193, $\nu$ small, shift only
   along the plates) and the low-Mach cylinders ($\nu \approx 0.0127$, T = 0.2) have the band at
   $\lvert\lambda\rvert$ 1.0 to 1.1; the stabilizer holds them (`lbm.stability` reports how often).
3. **Why the edge is where it is.** The algebra gives the formula, and the single-entropy closure
   (above) shows the edge is the price of matching the ideal gas's moments on a lattice that cannot
   carry them entropically. A positive node-block metric in which $J$ is self-adjoint does not exist for
   the moment-matched closures even on their stable side, so their neutral region is not a
   contraction; the entropic one has one by construction.
4. **Multi-speed lattices.** No closure on D2Q25 or D2Q49 was found with a wider stable range
   than D2Q9's at the lattice's own temperature window; a closure that matches the higher
   moments in a positive way is the open question, and the closed form for $n \ge 5$.
5. **A wall effect hidden by it.** With `G: extended` the old Grad link wall left a one-cell
   density spike beside each wall; the ghost wall is clean at Re 200 and 1000, so the ghost-wall
   checks at Re >= 60 use `extended`.

Related: [lattice shift dissipation](lattice_shift_dissipation.md),
[the compressible physics](../../kinetic-theory/compressible.qmd).

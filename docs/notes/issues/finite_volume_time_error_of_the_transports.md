---
kind: issue
area: finite_volume
status: open
opened: 2026-10-30
---

# The time error of the finite-volume transports: a dt² phase error, its source not settled

A small acoustic wave on a periodic box, run on the default `mp5` reconstruction, carries a phase
error that is second order in the step and not small next to the spatial one at moderate
resolution. Both transports have it. For the face-flux transport it matches the midpoint rule of
its time quadrature to a few per cent; the semi-Lagrangian transport has no such rule and still
shows one, so the attribution is a hypothesis. This note holds the measurements and what to do
about it if it is ever worth doing.

## Measurement

`testing/finite_volume_2d_uniform` on `[N, 4]` cells, length 1 along `x`, a right-going wave
`rho = 1 + eps cos(kx)`, `u = c eps cos(kx)`, `T = 1 + (gamma - 1) eps cos(kx)`, `eps = 1e-3`,
`k = 2 pi`, `c = sqrt(gamma R T) = 1.1832`, `mu = 1e-6` unless stated, `solver.cfl` as stated, run to
`t = 0.5351` (the step count scales as `N / CFL`). The amplitude and phase of the density are read
from its `cos` and `sin` projections against the exact travelling wave, and the phase is the
number below (radians; `omega t = 3.98` of them were travelled).

Run it with reconstruction on: the fixture has MUSCL off, which is first-order face
reconstruction (amplitude loss `0.22 / 0.12 / 0.06` at `N = 32 / 64 / 128`, shrinking with the CFL
number: upwind diffusion), so a first look at it measures the wrong scheme. Switch it on with
`case.solver.transport.reconstruction.muscl=true`; the semi-Lagrangian transport with
`~case.solver.transport` and `++case.solver.transport={type: semi_lagrangian}`.

Face-flux transport, phase error:

| N   | CFL 0.4 | 0.2     | 0.1     | 0.05    |
| --- | ------- | ------- | ------- | ------- |
| 32  | +2.5e-4 | +5.8e-5 | +9.0e-6 | -3.3e-6 |
| 64  | +5.9e-5 | +1.0e-5 | -1.8e-6 | -4.9e-6 |
| 128 | +1.0e-5 | -1.8e-6 | -4.8e-6 |         |

The amplitude is 0.99997 throughout and `max |rho' - exact| / eps` sits at 2.4e-3 at every `N` and
CFL: that is the nonlinear steepening of the exact (nonlinear) solution against the linear one
(and the floor of about -5e-6 in the phase), not a physics error.

- **Order in time.** At fixed `N`, the part that depends on the CFL falls by 4.0 to 4.1 for each
  halving: second order. At fixed CFL it falls by 4 to 6 per doubling of `N`, which is `dt ~ dx`,
  not the fifth order of the reconstruction. The spatial part of the phase error is at most a few
  1e-6 here.
- **Independent of the collision.** The change of phase between CFL 0.4 and 0.2 at `N = 64` is
  `+4.86e-5` (`mu = 1e-6`), `+4.86e-5` (`1e-4`), `+4.60e-5` (`1e-3`), `+4.42e-5` (`3e-3`),
  `+4.43e-5` (`1e-2`): `tau / dt` from 4e-4 to about 4, a variation of 10 %, with the order 4.0 to
  4.1 throughout. The viscous dispersion (a phase of up to -6e-2 at `mu = 1e-2`) does not depend on
  `dt` and cancels in the difference. So the trapezoid rule of the collision is not the source.

## The hypothesis for the face-flux transport

The cell is updated by its collided populations minus the divergence of the face fluxes (Eq. 52,
`DugksTransport.advect`), each flux built from the half-step bar populations: the midpoint rule in
time. For a wave of frequency `omega = k c` its relative error per step is `(omega dt)^2 / 24`, so
over `t` the phase error is `omega t (omega dt)^2 / 24`:

| N   | CFL | prediction | measured, floor of 5e-6 removed |
| --- | --- | ---------- | ------------------------------- |
| 32  | 0.4 | 2.62e-4    | 2.55e-4                         |
| 32  | 0.2 | 6.56e-5    | 6.28e-5                         |
| 32  | 0.1 | 1.64e-5    | 1.40e-5                         |
| 64  | 0.4 | 6.56e-5    | 6.40e-5                         |
| 64  | 0.2 | 1.64e-5    | 1.55e-5                         |
| 64  | 0.1 | 4.10e-6    | 3.2e-6                          |
| 128 | 0.4 | 1.64e-5    | 1.55e-5                         |

## What does not fit

The semi-Lagrangian transport integrates over the exact swept interval, so it has no midpoint
rule, and at `N = 64` it still has a dt² error of the same size and the other sign: the phase
changes by `-4.28e-5` from CFL 0.4 to 0.2 and `-1.07e-5` from 0.2 to 0.1 at `mu = 1e-6` (order
4.0), and by `-1.8e-5` and `+1e-6` at `mu = 1e-2`, so it depends on `tau / dt` where the face-flux
one does not. Its error looks like the splitting of collide and stream (at `tau << dt` the
collision projects onto the equilibrium every step and the stream then smears it over the node
speeds `xi`, not over `c`), not a quadrature. So a dt² phase error of this size is not particular
to the midpoint rule, and the agreement above may be partly a coincidence. What is established is
the size, the order, and the independence of the collision for the face-flux transport.

## How much it matters

At 20 points per wavelength and CFL 0.4 the relative phase error per radian travelled is of order
1e-4 (the node speed over the sound speed was assumed, not measured), about 0.1 rad after a hundred
periods. A fifth-order spatial error at that resolution is of the same size. It is a concern for
long-time wave propagation (acoustics, long advection), not for shocks or for turbulence at the
resolutions of the shelf, where the limiter and the spatial error dominate. Lowering the CFL is
the cheap cure: the error falls as CFL², the cost as `1 / CFL`.

The trapezoid rule of the collision is not the place to look. The collision is exact in the
stiff limit and the error does not move with `tau / dt` over four decades, so a higher-order
collision solver (exponential, BDF2) would change nothing here. What the trapezoid does lack
is L-stability, which is a separate matter handled by the per-mode operator
(`neurde/solver/lbm/collisions/modal.py`, ghost modes at a step rate of 1).

## Options (none built)

1. **A higher-order quadrature of the face flux in time**, Simpson on the fluxes at `t`,
   `t + h` and `t + dt`, the last from a predicted state: a second face pass per step.
2. **A dispersion correction.** The leading error is `(dt^2 / 24) d^2 F / dt^2`, which in the
   collisionless limit is `xi^2 d^2 F / dx^2`, a local spatial term with no state. With
   collisions the time derivative of the flux has the collision term in it and it is not that
   simple.
3. **A multistep estimate** of `d^2 F / dt^2` from the stored fluxes of two earlier steps: third
   order effectively, but new state to checkpoint (`ComponentState`) and an adaptive `dt` and the
   realizability limiter to get past.

## The experiment that would settle the attribution

Replace the flux quadrature of the face-flux transport in a scratch copy (option 1) and rerun the
table above. If the dt² part falls by the factor the midpoint rule predicts, it is that; if it
does not move, it is the collide-stream coupling that both transports share, and the options above
are the wrong ones. Also not run: a wavenumber scan (the midpoint rule goes as `k^3` at fixed
`dt`), a collisionless case (`mu` large enough that `tau >> dt`, where the error should go as the
node speeds, not `c`), the semi-Lagrangian table at `N = 32` and `128`, and a vortex, which would
say whether the error is the same for the shear and entropy modes.

## Update: the seed is not the source (2026-11-30)

A run that starts on the equilibrium has a start-up offset when `dt` is not small against `tau`. It is
a constant offset in the amplitude and the phase, and it does not move with the CFL number. It is
not the dt-squared error of this note. The offset is removed by
the consistent initialization (now the default); the measurements are in
[consistent_initial_populations_at_large_steps.md](../research/consistent_initial_populations_at_large_steps.md).

A second measurement answers the question of the seed directly. On `testing/finite_volume_sl_periodic`
(128 cells, `mu = 1e-3`) the wave starts on the exact eigenvector of the kinetic model,
so no start-up is left. The phase error against the model's eigenvalue after one period is still
second order in the step, for both transports:

| transport | CFL 0.9 | CFL 0.45 | CFL 0.2 |
| --------- | ------- | -------- | ------- |
| SL        | 1.0e-4  | 2.5e-5   | 5.1e-6  |
| DUGKS     | 1.3e-4  | 3.3e-5   | 6.4e-6  |

The error falls by 4.0 for each halving of the step, and the equilibrium start and the consistent start
give the same numbers to 1e-6 at this viscosity. So the semi-Lagrangian error above is not a seed
effect. What remains open is what it is: the midpoint rule of the quadrature for the face-flux
transport, or the collide-stream coupling that both transports share.

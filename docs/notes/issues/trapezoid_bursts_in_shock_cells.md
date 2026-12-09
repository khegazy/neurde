---
kind: issue
area: finite_volume
status: open
opened: 2026-12-03
---

# The trapezoid collide leaves bursts of departure from the equilibrium in shock cells

In the Mach 8 box of `tests/solver/finite_volume/transport/test_large_step_gas.py` (compressible MHD on the
semi-Lagrangian transport, `mp5`, 64 by 4 cells, 60 steps) the stored populations of the shock cell differ from the
equilibrium by up to 7e4 where the cell holds a mass of 1. The viscous time there is $0.02\,\Delta t$, so the
trapezoid multiplies a departure by about $-0.92$ a step. The burst looks like a ringing of that mode with the
realizability limiter acting in the cell. That reading is not tested. The conserved totals drift with the size of the burst.

Largest $|\tilde f - f^{eq}|$ of the mass population over the run, and the worst drift of the mass and the energy
totals, by CFL number:

| CFL | Before the change of the collide offset | After it       |
| --- | --------------------------------------- | -------------- |
| 1.5 | 8.6e1, 1.1e-14                          | 9.5, 1.8e-15   |
| 2.0 | 1.6e1, 5.7e-15                          | 2.8e4, 4.6e-13 |
| 2.5 | 4.1e1, 1.1e-14                          | 5.3e4, 4.5e-11 |
| 2.7 | 7.1e4, 6.3e-12                          | 4.2e5, 2.1e-11 |
| 2.8 | 4.1e4, 1.4e-12                          | 9.1e1, 3.9e-14 |
| 2.9 | 1.2e2, 6.4e-14                          | 1.7e3, 4.2e-13 |
| 3.0 | 6.7e1, 1.6e-14                          | 7.0e4, 2.4e-10 |

So the bursts exist without the change, at two of the seven CFL numbers, and the change moves them to four. The drift
follows the size of the burst when the burst is above $10^4$. The ratio of the drift to the burst is then
$2\cdot10^{-17}$ to $9\cdot10^{-17}$, except at CFL 2.5 and 3.0 after the change ($8\cdot10^{-16}$ and
$3\cdot10^{-15}$). The cumulative moves of the offset account for 7 per cent of the energy drift at CFL 3. The rest of
the excess is not explained. Below $10^4$ the drift sits on the floor of roundoff and the ratio means nothing.

In the steps before the first burst at CFL 3 the offset moves by 13 per cent at most, and in the steps of the burst by 0.1
per cent, so the burst is not the move itself. A small change of the history starts it. What a fix would do is open: a
bound on the departure that the trapezoid keeps, a step that damps the mode (the stage schemes relax a kick in one step),
or a limiter that sees the mode.

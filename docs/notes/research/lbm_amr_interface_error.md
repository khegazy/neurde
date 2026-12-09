---
kind: research
area: lbm
status: measured
opened: 2026-11-12
---

# The interface error of the lattice Boltzmann slab: what makes it, and what removes it

**Status:** measured, 2026-11-12, with probes that are not in the test suite. A 2-D weakly
compressible Taylor-Green shear on D2Q9, a $32^2$ box, a slab of the middle half at ratio 2
(`neurde/solver/lbm/amr/`, `docs/lattice-boltzmann/amr.qmd`); the error is the maximum over
the box of the velocity (the density for a pulse) against the uniform fine grid, over the
amplitude of the flow. One case, one ratio, one run per setting.

## At Re 100 the limiter of the ghost-cell interpolation makes it

The error of a slab whose ghost cells are interpolated with the limited slope of the
finite-volume solver (`prolong` with `minmod`) is at the velocity antinodes in the first coarse
column beside the interface: the limiter is zero at an extremum, and the children there repeat
their parent. With the uniform fine grid's own collided populations as ghost cells it is gone,
and the error of the other direction (what the patch sends the coarse level) is not the
cause. On the first substep the mass-flux error on the links that enter the patch is
$9.5\times10^{-5}$ with minmod slopes and $1.1\times10^{-5}$ with unlimited central slopes from
the exact coarse-grained data, at every step. The coarse level's own truncation adds 2 to
$5\times10^{-5}$ and the second substep's ghost data, which the collision has not updated, about
$5\times10^{-5}$ whichever interpolation is used.

Whole-box error at step 80 (the coarse level alone: $4.8\times10^{-3}$):

| ghost interpolation                                                                            | whole box          |
| ---------------------------------------------------------------------------------------------- | ------------------ |
| minmod (the finite-volume solver's)                                                            | $7.0\times10^{-3}$ |
| van Leer                                                                                       | $5.6\times10^{-3}$ |
| MC                                                                                             | $4.7\times10^{-3}$ |
| central slopes, scaled so a child stays in the range of its $3^D$ neighbours (the hierarchy's) | $4.5\times10^{-3}$ |
| unlimited central slopes                                                                       | $4.2\times10^{-3}$ |

A shear layer on the interface and a Gaussian pulse across it are insensitive to the
choice; no minimum population differs between them. Piecewise-constant ghost cells (Rohde's
original) are worse at Re 1000 for BGK and MRT. At ratio 2 the three-point conservative
parabola is the linear central scheme. The scaling costs little of the unlimited slope's gain
($4.5$ against $4.2\times10^{-3}$) and cannot make a population leave the range of its
neighbours, which the unscaled slope does on random data (a child of $0.43$ in a
neighbourhood whose smallest cell is $0.50$).

The same interpolation makes the initial patch follow a smooth wave: its populations are the
fine grid's to $8.6\times10^{-5}$, and $1.7\times10^{-4}$ with minmod.

## At Re 1000 the collision decides

With $\tau_c = 0.5055$ the slab is worse than the coarse level alone for BGK, and the
error is in the far coarse region, from noise that is not damped; exact ghost cells and exact
coalescence data do not remove it. A rescaling of the non-equilibrium part by
$\alpha = (\tau_f - 1)/(r(\tau_c - 1))$, which matches the measured post-collision ratio of
the levels (0.438 against 0.435 to 0.439 at Re 100), makes it worse for every collision
tried (BGK at Re 100: 3 to 6 times; regularized at Re 1000 on the ghost cells only: 1.1 times,
on both directions: unstable or above 0.3; MRT: 2 to 8 times on the ghost cells, unstable on
the outgoing populations) and breaks the conservation (drift $10^{-6}$ to $10^{-4}$).

Whole-box error at step 200 over the coarse level alone, by collision and ghost
interpolation:

| collision              | minmod             | central, scaled (the hierarchy's) | coarse alone       |
| ---------------------- | ------------------ | --------------------------------- | ------------------ |
| BGK                    | $1.7\times10^{-2}$ | $1.5\times10^{-2}$                | $4.9\times10^{-3}$ |
| regularized            | $5.9\times10^{-2}$ | $5.5\times10^{-2}$                | $5.4\times10^{-3}$ |
| recursive regularized  | $4.0\times10^{-2}$ | $3.8\times10^{-2}$                | $5.6\times10^{-3}$ |
| MRT (Lallemand-Luo)    | $1.3\times10^{-2}$ | $6.6\times10^{-3}$                | $8.8\times10^{-3}$ |
| `hrr`, $\sigma = 0.98$ | $1.3\times10^{-2}$ | $1.2\times10^{-2}$                | $5.0\times10^{-3}$ |
| `hrr`, $\sigma = 0.9$  | $9.0\times10^{-3}$ | $5.3\times10^{-3}$                | $5.7\times10^{-3}$ |
| `hrr`, $\sigma = 0.7$  | $1.1\times10^{-2}$ | $9.2\times10^{-3}$                | $7.5\times10^{-3}$ |

The regularized collisions, which drop the ghost modes, are the worst; the hybrid recursive
regularized collision with $\sigma = 0.9$ and the hierarchy's slopes is below the coarse level
alone, and with minmod slopes it is 1.6 times it. At Re 100 (step 80, the coarse level alone
$4.8\times10^{-3}$) `hrr` at $\sigma = 0.9$, the recursive regularized collision, BGK and MRT
are $4.4$, $4.4$, $4.5$ and $4.0\times10^{-3}$ with the hierarchy's slopes and $6.7$, $6.7$,
$7.0$ and $7.3\times10^{-3}$ with minmod.

This agrees with Astoul et al. (J. Comput. Phys. 418, 2020), who attribute the noise at a
grid refinement interface to non-hydrodynamic modes aliased by the change of resolution and
remove it with the hybrid recursive regularized collision (read: abstract only).

## Not measured

Three dimensions, ratios of 3 or more, a shock or an acoustic pulse with a collision other
than BGK, the entropic and learned collisions, a patch with an obstacle, and any $\sigma$
between 0.7 and 0.98 other than 0.9.

---
kind: plan
area: lbm
status: open
opened: 2026-10-11
---

# Interpolated streaming: what is still open

**Status:** open. A population that lands between nodes is interpolated along its link
by `solver.interpolation` (a Lagrange kernel of degree 1 to 5, or a cardinal B-spline of
degree 3 or 5), for the constant fractional `lattice.shifts` and for a per-cell link
scale `n(x)` (`neurde/solver/lbm/stream/interpolation.py`,
`StandardStream.link_pulls`). How it works, how it was verified and the defects found
on the way are on [the lattice page](../../kinetic-theory/lattice.qmd) and in
[the acoustic medium](../../kinetic-theory/physics.qmd). This page keeps only what is not
done.

## Open

1. **A spline up to the interface.** A cell uses the B-spline only where every cell its
   prefilter reads lies in its own medium and inside the domain (18 cells either side
   for the cubic, 28 for the quintic, plus the stencil: `StandardStream.spline_cells`).
   Within that distance of an interface or an open face it uses Lagrange of the same
   degree, centred where it fits and cut to degree 2 where it does not
   (`CUT_STENCIL_DEGREE`), so the interpolation is Lagrange's there. A layer thinner
   than twice that distance is Lagrange throughout. Closing the band means filtering
   each region as a signal of its own, with the field extended across the interface by
   a polynomial of the spline's degree (the ghost points of the phononic lattice solid)
   so the order is kept; the extension has to be linear in the field, so it can be built
   once and applied with the filter. Not started.
2. **The cost of the per-cell gathers.** The prefilter is no longer what a spline step
   pays for (it is one transform; `StandardStream.spectral_prefilter`), but a step of a
   fractional medium is slow whatever the kernel: about 46 ms at 1024² on an RTX 5090,
   the same to within 15 % for Lagrange 5 and the cubic and quintic splines, which differ
   in the number of gathers. Each of the `degree + 1` taps is a gather with its own
   integer index tables and weights. The cause has not been profiled. Candidates: the
   index tables (int64, one per axis per tap), the weights multiplied in as separate
   passes, and cells that share a whole step (every cell of a uniform layer) being
   gathered when a shift would do.
3. **A limited kernel** for shocks (a min/max or WENO-type limiter), since a
   higher-order kernel is not monotone. Tried on the constant lattice shift and not
   adopted: [the shift and its dissipation](../research/lattice_shift_dissipation.md). The K3-TVD
   limiter function is `k3_phi` in `neurde/solver/finite_volume/transport/flux_read.py` (the finite-volume solver's
   flux-form read); the stream has no limiter, so the K3 variants of that comparison cannot
   be rerun from the repo. The slope limiters (minmod, van Leer, MC, Superbee, Sweby) are in
   `neurde/utils/limiters.py`. The semi-Lagrangian
   papers use the K3 kernel with a TVD limiter for `|σ| < 1`
   ([semi_lagrangian_finite_volume.md](semi_lagrangian_finite_volume.md), "What the papers do").
4. **Domain decomposition.** (The semi-Lagrangian finite-volume stream, [semi_lagrangian_finite_volume.md](semi_lagrangian_finite_volume.md),
   needs the same, with a window radius of two for a cubic kernel at CFL one.) The halo must cover the largest integer displacement plus
   the stencil half-width, and for the spline the prefilter's reach; today the halo is
   one cell, so `degree > 1`, a fractional link scale and the interface scatter are
   refused under it.
5. **Walls and obstacles.** Bounce-back and Bouzidi links assume unit-link streaming, and
   the faces that read the velocity (inlet, pressure outlet, the outflows) and obstacles
   are refused where a cell's links are not the lattice's. Neumann faces and the
   absorbing sponge are supported, with the stencil cut at the face. A constant fractional
   `lattice.shifts` with an obstacle conserves mass (the shift is taken inside the fluid,
   `shifted_within`); what remains is the wall layer of `reconstruction: halfway`: a quiet gas has a 10 to
   20 % pressure error at the wall node at shift 0.3 to 0.55 (3 % unshifted) and a spurious
   velocity of 0.07 at 0.55, from the stale populations that arrive across the integer
   links ([obstacle-walls.qmd](../../lattice-boltzmann/obstacle-walls.qmd), "Walls
   on a shifted lattice"). The Grad ghost wall (`reconstruction: grad`) holds a quiet gas
   on a shifted lattice, so the error is not there. A per-cell link scale with an obstacle is still refused.
6. **Conservation.** A displacement that varies in space does not conserve mass,
   momentum or energy; the error falls with the degree (Wilde et al., _Phys. Rev. E_
   **101**, 053306 (2020)). A flux-form scheme would conserve and is out of scope.
7. **Not yet run.** The B-spline with an oblique wave, with a Neumann face on the real
   solver, and in 3-D (the code is written for any dimension); a medium on a shifted
   lattice, whose links are not `n` times the lattice's, is refused.

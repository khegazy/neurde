---
kind: plan
area: lbm
status: open
opened: 2026-10-14
---

# KBC: what is built, and what is open

**Status:** open. Raised 2026-10-14 with the `kbc` and `kbc_central` collisions
(`neurde/solver/lbm/collisions/kbc.py`, `docs/lattice-boltzmann/collisions.qmd`).

## What is built

Bösch, Chikatamarla and Karlin (2015) KBC with the deviatoric stress alone in $s$ (their
KBC-N1 and KBC-C1 in the bulk-viscosity sense), the stabilizer from their closed form
(Eq. 39), on every product lattice of at least three nodes per axis, from the Hermite modes
of the lattice (`product_hermite`). One population (`F`), the entropic closure; a Guo force is taken against the state equilibrium.

## Open

1. **The partition on D3Q27 is not the paper's.** The paper's $s$ is the deviatoric stress in
   the _natural_ (monomial) moments, Table I. Built here it is the stress in the Hermite
   modes. The two projections are the same matrix on D2Q9 (checked to $10^{-17}$ against the
   inverse of the monomial moment matrix) and differ by up to 0.14 in an entry on D3Q27. The
   paper reports no dependence on the choice, for its eight models and its Kida vortex and
   decaying-turbulence cases; nothing here has tested that. A `natural` basis would be the
   monomials of a product lattice, built the same way as `product_hermite`. It is worth
   building if a 3-D comparison against the paper's numbers is wanted.
2. **KBC-N2 to N4 are not built** (trace of the stress, the third-order tensor, or both in
   $s$). With the trace in $s$ the bulk viscosity is the shear one and does not move with
   $\gamma$, which may matter for compressible flows and for acoustic damping.
3. **$\gamma$ leaves $(0, 2)$: measured (2026-10-14), not a defect of Eq. 39.** The exact root of
   Eq. 37 leaves it in the same cells (the central frame more), the entropy is flat there (relative
   entropy of $f'$ within $10^{-5}$ of the root's), and the cause is cells whose $\Delta h$ is at noise
   level, where $\gamma$ is a ratio of two small numbers. The harm criterion is $0 \le \beta\gamma \le 2$
   (the rate $|1 - \beta\gamma| \le 1$ at which $h$ is multiplied). Bösch et al. (2015) bound nothing and
   show $\gamma$ only within 1.8 to 2.1 (3D Kida vortex at Re = 6000). `simulate_stability.bound=contraction`
   implements the bound as an option of the `kbc` stability model (off by default; not in the paper) and changes none of the ladder
   statistics; the paper's regularized control is `simulate_stability.rule=regularized`. The learned-stabilizer
   consequence: Eq. 39 is a poor regression target in these cells (a ratio of noise), and in the central
   frame it is the constant $1/\beta$ to three digits. See `collisions.qmd` for the table.
4. **Forcing and a second population are refused.** The Guo source is built for BGK, and the
   entropic scalar product is not defined for the energy or magnetic populations. A KBC
   for the compressible physics needs the paper's treatment of the energy population, which
   is not in the papers read. The refusal is `KBC.roles = {MASS}`, at build. Three blockers
   for the compressible physics, none of them a published result either way (the KBC papers
   are isothermal; the compressible entropic line of Frapolli et al. is a single-relaxation
   collision, not KBC; searched 2026-10-20, abstracts only):
   1. the physics has two populations (`F`: mass and momentum, `G`: energy), and KBC's
      entropy condition is for one: a split of `G`, and what $\gamma$ means for the pair,
      would be new modelling (entropic BGK derives $\alpha$ from `F` and reuses it for `G`);
   2. the sources (Guo, the IBM energy source) assume BGK: a source with a trace or ghost
      part would relax at $\beta\gamma$ instead of $1/\tau$;
   3. the `extended` closure is not positive on a shifted lattice (negative in about 75 % of
      the cells of the stable supersonic cylinder), and the entropic scalar products divide
      by $f^{eq}$ (`lattice_shift_dissipation.md`).
5. **`kbc_central` breaks the compiled graph** at the `shift_along_axis` call (the graph-break
   log points at its `sum(generator, start=...)` line; `recursive_regularized` shifts through
   the same function and breaks there too). Not diagnosed further.
6. **Quality is measured on one case only (see `collisions.qmd`).** The collisions complete the stability ladder (BGK stops at
   $32^2$ to $128^2$); whether they dissipate the right amount of energy against the
   coarse-grained 256$^2$ reference is the Stage 1 baseline in `subgrid_dissipation_plan.md`.

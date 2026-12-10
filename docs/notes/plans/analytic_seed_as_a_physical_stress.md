---
kind: plan
area: config
status: open
opened: 2026-12-01
---

# The analytic seed as a physical stress

**Status:** open, a proposal. Nothing here is built. The field `initialization_policy` is gone
([the decision](../decisions/initial_populations_have_no_policy.md)).

A registered `population_corrector` returns an `F` correction for the lattice Boltzmann population. The Taylor-Green
corrector writes it through `nu` and not through `tau - 1/2`
(`non_equilibrium_from_strain` in
[non_equilibrium.py](https://github.com/khegazy/neurde/blob/main/neurde/initialization/non_equilibrium.py)),
so the formula is solver-neutral in the BGK Chapman-Enskog sense. The populations it corrects are not. The transformed
distribution of the finite-volume solver is not the lattice `F`, and the finite-volume solver refuses a corrector for that reason
(`FiniteVolumeSolver.takes_population_corrector`).

**The proposal.** A corrector returns a physical quantity, the non-equilibrium stress `Pi_neq`, and each solver maps it onto
its own populations. This is a proposal. It is not an existing design, and it has not been checked.

**Why it matters less now.** The consistent initialization works for the finite-volume solver with no hook. The analytic part is the better start
only where a closed form exists (smooth periodic flows), and there it saves the iteration.

**Work.**

1. Change the hook contract from "`F` correction" to `Pi_neq`, with a mapping for each solver.
2. Validate on Taylor-Green against the existing analytic hook.
3. Compare the analytic start with the consistent one on the same case. The analytic start has no step of the solver in it, so
   it differs from the part that the step keeps by the first order of `dt`.

## Related

- [consistent_initial_populations_at_large_steps.md](../research/consistent_initial_populations_at_large_steps.md)
- [observable_only_lattice_bootstrap.md](observable_only_lattice_bootstrap.md)

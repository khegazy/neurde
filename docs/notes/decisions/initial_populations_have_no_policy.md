---
kind: decision
area: config
status: decided
opened: 2026-12-01
---

# A start has no `initialization_policy`

The physics parameter `initialization_policy` (`equilibrium`, `analytic`, `mei2006`) is removed. An observable-only start
takes one of two non-equilibrium parts, and the case decides which by what its initializer registers.

- An initializer that registers a `population_corrector` gets the analytic part. The Taylor-Green and the
  decaying HIT cases do.
- Every other start gets the consistent initialization (`ConsistentSeed`): the iterated step of the solver.

**Why.** The values `equilibrium` and `analytic` were fixed by whether a corrector existed, so the field only repeated
that and could disagree with it. The third value, the iterated step, gave a better start than the equilibrium on every
case measured, for 4 to 20 solver steps. The default was the only reason to keep the equilibrium start, and the wide
suite showed that the default had to change. The triage is in
[the research note](../research/consistent_initial_populations_at_large_steps.md).

**What stays.** The bare equilibrium is the first iterate, the fallback when the iteration cannot run, and the
placeholder of a refined patch (`settle=False`). A solver that cannot take a corrector (`takes_population_corrector`, false
for the finite-volume solver) refuses one. A test that needs the equilibrium asks for it (`settle=False`, `equilibrium=True`,
`equilibrium_start=True`).

**What does not follow.** The forced HIT cases register no corrector, so they take the consistent start on one rank and
on several. They started on the equilibrium before. Nobody recorded whether that was meant.

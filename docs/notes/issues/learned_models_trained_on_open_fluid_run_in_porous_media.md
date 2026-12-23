---
kind: issue
area: models
status: open
opened: 2026-12-22
---

# A learned model trained on open fluid runs in a porous medium without complaint

**Status:** open (2026-12-22).

## The rule (decided by the maintainer)

A learned method that was trained on open fluid must not be evaluated, or deployed, with the
equilibrium of a porous medium.

A porous medium (`case.porous_medium`) has a fluid fraction `eps` in every cell, recorded as the
observable `porosity`. Its physics is the *porous variant* of the case's physics
(`neurde/porous/physics.py`). Both solvers carry the pore variables of [@Gusev2026, Eqs. 2-4]: the
mass per bulk volume `eps rho` and the pore velocity `w = u / eps`. The equilibrium is built from
them, and the momentum flux is `eps p I + M w w`. A network trained where `eps = 1` everywhere has
never seen these inputs, so its output in a medium is outside what it was trained on.

The reverse is allowed. A model trained in a porous medium may run on open fluid, because at
`eps = 1` the pore variables are the open-fluid ones.

## What is checked today

- A **fully learned collision** (`type: learned`, such as Corbetta) refuses two things at compose
  (`neurde/config/run_models.py`, around line 250). It refuses any forcing term, which includes the
  Darcy-Forchheimer drag of a medium (`neurde/config/components/forcing.py`, around line 215). It
  also refuses any subgrid closure (`eddy`, `effective`, `shock`), which includes the Bruggeman
  effective viscosity. So it is refused in a medium with drag. It is accepted in a medium without
  drag.
- A **learned scale** (learned entropic BGK, learned KBC) and the **learned relaxation rate**
  (`tau_net`) are accepted in a porous medium. `tau_net` was designed for one and may read `eps` as
  a feature (`neurde/config/components/porous_medium.py`).
- **Learned equilibrium closures** are accepted in a porous medium.
- A checkpoint records an *interface*: the component name, the resolved model config and the
  lattice config (`neurde/checkpoints/interface.py::component_interface`). Every load compares it
  with the run's (`verify_interface`). It records nothing about the case the model trained on.
  The store also writes `model_config.yaml`, `lattice_config.yaml` and `train_config.yaml` beside
  the checkpoint (`neurde/checkpoints/store.py`, around line 183). None of them records whether
  the training case had a porous medium.

So nothing can tell, at load, whether a model trained on open fluid.

## Proposal (the coordinator's, not decided)

**Recommended: record the medium in the interface.** Add one entry to the interface,
`porous: bool`, set from whether the training run's case states `porous_medium`. `verify_interface`
then refuses a checkpoint with `porous: false` in a run whose case states a `porous_medium`, and
names the rule in its message. A checkpoint with `porous: true` loads in either kind of run.

- The check is in one place, the load. It covers every learned component that loads weights:
  collisions, the learned relaxation rate and learned equilibrium closures.
- It follows the data the model trained on, not its type. So a future fully learned collision
  trained in a medium is accepted, and a `tau_net` trained on open fluid is refused.
- The entry must be exempt from the "the interfaces must be equal" comparison and checked by
  the one-directional rule above. `verify_interface` compares interfaces leaf by leaf today, so
  this needs a small special case or a separate field next to `interface` in the checkpoint.

**Alternative: a compose-time rule.** Refuse a fully learned collision whenever the case states
`porous_medium`. It is a few lines in the `run_models.py` validator above. It does not follow the
rule exactly: it blocks a fully learned collision trained in a medium, and it lets through a learned
scale, `tau_net` or a closure that trained on open fluid.

## Open questions

1. Checkpoints written before the entry exists have no `porous` field. Should they count as
   trained on open fluid, which refuses them in a medium, or load with a warning?
2. Should the rule also cover `simulate` and `train_solver` runs that start from pretrained
   weights, or only `eval_*`? With the interface approach it covers every load, which seems right.
3. Are there trained checkpoints of `tau_net` from porous cases that must keep loading? They
   would need `porous: true` written into them once.

## Tests to add

- A checkpoint trained on an open-fluid case is refused when it is loaded into a porous case, with
  a message that names the rule. One test per kind: a learned scale, `tau_net` and a learned
  equilibrium closure.
- A checkpoint trained on a porous case loads into a porous case and into an open-fluid case.
- An old checkpoint with no entry behaves as open question 1 decides.

## Related

- [models_do_not_declare_what_they_fit.md](models_do_not_declare_what_they_fit.md): the same kind
  of gap, for lattices, dimensions and physics.

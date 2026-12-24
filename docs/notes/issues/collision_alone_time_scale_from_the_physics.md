---
kind: issue
area: lbm
status: open
opened: 2026-12-22
---

# A collision evaluated alone reads its time scale from the rollout, not from the physics

**Status:** open (2026-12-22).

## The rule (decided by the maintainer)

The relation between viscosity and the relaxation time `tau` depends on the physics, so it lives on
the physics scheme. Each collision uses that `tau` in its own way. For example, BGK relaxes at
`1/tau`, the entropic BGK at `alpha / (2 tau)`, and KBC applies `1/tau` to the shear moments.

## What exists

The physics schemes hold the relation as instance methods (`neurde/physics_schemes/base/physics.py`):

- `viscous_time(observables, *, dt, node_variance)` is abstract, and each physics implements it.
  It gives the viscous time `t`, which is `mu / p` of the observables, for example `nu / theta0` for
  an isothermal fluid.
- `viscous_times(...)` gives the viscous time of each population. A physics overrides it when its
  populations dissipate differently, such as MHD.
- `get_collision_time_scale(**observables)` gives `tau = 1/2 + t` at one lattice step, with the
  viscous time floored at its validity bound (`neurde/units/relaxation.py`).

In a run, the lattice solver's collide step (`neurde/solver/lbm/collide_step.py`, `time_scale` and
`relax`) builds the `tau` a collision reads, in three stages:

1. The physics' viscous time, floored, as `tau = 1/2 + t`.
2. What the subgrid closures add: the effective viscosity, the eddy viscosity and the shock
   viscosity (`solver.subgrid.time_scale`).
3. The floor of the boundary conditions (`tau_floor`, set by a pressure outlet).

It writes the result to `fields.mesoscopic["time_scale"]`, and the viscous time after all three
stages to `fields.mesoscopic["viscous_time_<label>"]`, which every rollout records.

## The defect

A collision evaluated alone (`eval_collision`) has no solver and no physics instance. Its context
holds only the physics _class_ (`NeurdeContext.physics_cls`), and the class cannot compute
`viscous_time`: that needs the parameters, the lattice and the precision of a built physics. The
numeric methods read `tau` (`entropic/numeric/newton.py`, `piecewise.py`, `entropy_limiter.py`,
`kbc/kbc.py`, `kbc/numeric/closed_form.py`), so they cannot be evaluated alone without it.

**Temporary path (in the code now).** When the evaluated collision is numeric, `eval_collision`
reads the recorded `viscous_time_<mass population>` from the rollout. It sets
`fields.mesoscopic["time_scale"]` from that with the helper in `neurde/units/relaxation.py`. This
reproduces what the solver did exactly, including stages 2 and 3, but it depends on the rollout
having recorded the viscous time. A rollout without it is refused.

## What replaces it

1. **A collision evaluated alone holds a physics.** `get_model("collision")` (`neurde/__init__.py`)
   builds the case's physics with `get_physics(physics_config, lattice, context, logger=...)`, as
   the synthetic dataset already does (`neurde/data/synthetic/dataset.py`, around line 157). It
   hands the physics to the collision, or to the code that prepares the collision's fields.
2. **`tau` comes from the physics.** Before the collision runs alone, the time scale of each
   population it relaxes is `time_scale_of(floor_viscous_time(t))` with `t` from
   `physics.viscous_times(observables, **physics.lattice_step())`. This is stage 1 of the collide
   step, and the collide step and the alone path should call the same code, not two copies.
3. **Stages 2 and 3.** Once the subgrid reorganization lands (a plan is being
   written; it is not yet in the repository), the subgrid closures are tools that each
   collision applies itself. A collision evaluated alone then applies them the same way as in a
   run, so stage 2 needs no special handling. The boundary floor (stage 3) applies only at
   boundary nodes, which a collision evaluated alone does not have. That should be stated, not
   copied.
   Three things only the solver supplies today must then be supplied to a collision built alone:
   the domain facts that the closures check (`bind_periodic_axes` and `require_domain`), the
   `own_time` flag of a population that relaxes at a time of its own (the magnetic field of MHD),
   and the statement that no boundary floor applies.
4. **Remove the temporary path.** Delete the `viscous_time_<label>` input that the task recipe adds
   for a numeric collision (`neurde/runtime/hydra/task_recipe.py`), and the code that sets
   `time_scale` from it. Its docstring points to this issue.

## Tests to add when it is fixed

- For a weakly compressible case, a compressible case (two populations) and an MHD case (its own
  resistive time): the `tau` a collision evaluated alone computes from the physics equals the
  `fields.mesoscopic["time_scale"]` of a solver step on the same state, to the bit, when no closure
  and no boundary floor are active.
- `eval_collision` of a numeric collision runs on a rollout that did not record `viscous_time_F`.

## Related

- The subgrid reorganization (plan in progress, not yet in the repository): where the closures of
  stage 2 move.

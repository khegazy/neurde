# TauNet: what changed for a user of the `tau_net` effective viscosity

TauNet used to be an effective viscosity, stated as `case.subgrid.effective: {type: tau_net, ...}`.
It is now a collision. What that changes:

- TauNet is now the method `tau_net` of the collision `learned_relaxation_rate`. It is
  selected in the model file's collision block (`model=tau_net`, which selects the preset
  `collision/learned_relaxation_rate/tau_net`), and not in `case.subgrid.effective`.
- It predicts a rate that replaces BGK's `1/tau`, recorded as `learned_rate`. The
  carrier's `time_scale` is now the physical `tau`, and the effective `tau` is
  `1 / learned_rate`.
- It acts after the eddy and shock closures, so the learned rate also scales their
  viscosity. Before, it scaled `tau` first and they added to it.
- It is the run's collision and relaxes as BGK does, so it no longer combines with the
  entropic, KBC or MRT collisions.
- It is still refused on a physics with more than one population.
- The floor that a boundary puts on `tau` is applied before the learned rate, and it no
  longer bounds the effective `tau`.
- It is a model, and it is deployed by the tasks that train or evaluate (`train_solver`,
  `eval_solver`). A `simulate` run no longer applies it. It does not train alone: a
  `train_component task.target=collision` run with it is refused when the config is
  composed.
- Forcing works with it as before.
- A finite-volume case refuses it through the collision check.
- Its checkpoints sit at the site `collision`, not `effective_viscosity`, and the
  `weights` key that loads them is `weights.collision`.
- Its config is `TauNetCollision`. The fields `alpha_min`, `alpha_init` and `alpha_max`
  are gone.

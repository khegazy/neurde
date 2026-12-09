---
kind: plan
area: models
status: proposed
opened: 2026-10-15
---

# One model across physics

**Status:** open design (2026-10-15). Nothing is built. The plan it came from was written 2026-10-11 and read from code, not
run; the points marked "re-check" were true then.

## Goal

Weights, model config and recipe independent of the case, with cross-physics training possible where the physics allows.
Physics-dependent parts (density, temperature, B) may not decouple fully. Done so far: models are files, weights are named, a
checkpoint states its interface, and one model trains on several cases of one physics and lattice
([docs/config/index.qmd](../../config/index.qmd)).

## What differs between physics

- **Variable vocabulary:** compressible rho, u, T; weakly compressible and acoustic rho, u; shallow water height, u; MHD rho, u, B.
- **Populations:** F; F and G; F and Gmag (`vector_2` hard-codes D = 2).
- **Conserved moments:** `EquilibriumRenormalization._get_target_moments` hard-codes `[density, density*velocity]` although
  each physics declares its `PopulationModel` moments (re-check).
- **Reference equilibrium:** a learned closure's comes from the case's analytic `simulate_equilibrium_closure.type` (re-check).

## Facts that make it plausible

- A closure is `coeff(features) x basis(c_q)`: Q never enters a weight shape and D enters only `basis_layers[0]` and the feature
  width (measured: the learned closure coefficient net is 3 wide and its basis net 2 wide on D2Q9). One closure can serve D2Q9 and D2Q16
  if the feature layout is fixed.
- The stability net is Q-bound when it reads a population (first layer 12 wide: 9 + density + 2 velocity on D2Q9).

## Hazards

- The lattice reference temperature theta_0 is 1/3 for D1Q3, D2Q9, D3Q19, D3Q27 and 1 for D1Q4, D2Q16, D3Q64: feed `T/theta_0`,
  `u/sqrt(theta_0)`.
- `normalization: batch` keeps running statistics per variable name, whose meaning differs across physics; a mixture should not use it.
- The finite-volume solver is `units: none` and stays out of a lattice-frame mixture until it states scales.
- Shallow water has no learned case, so a learned SWE closure has never run.

## Proposed design

A physics-owned adapter (variable names, conserved moments, reference equilibrium) in front of a shared trunk, with heads per
population kind and the conserved-moment projection outside the network. Order: stabilizer first, then closure, then a solver
surrogate. Evaluate: train on N physics, test on a held-out physics and on held-out cases of the seen ones, against single-case
models. Which variables and dimensionless numbers a model should see (state only, or also tau, Ma) is a physics question for
Kareem and Randy; see [stability_model_does_not_beat_a_constant.md](../issues/stability_model_does_not_beat_a_constant.md) for the first
conditioning arms.
Related: [models_do_not_declare_what_they_fit.md](../issues/models_do_not_declare_what_they_fit.md).

---
kind: plan
area: training
status: open
opened: 2026-10-15
---

# Solver training on a mixture of cases

**Status:** open, phases 1 and 2 built. `train_component` trains on several cases with `data=[a,b]`, and `train_solver` does too.
Mixture mechanics: [docs/config/training.qmd](../../config/training.qmd), "Pretraining on several cases".

## Goal

One set of learned weights, trained through rollouts of several problems. The reference problems are the three of
the neural equilibria pipeline: `sod/subsonic`, `sod/transonic` and `flow_around_objects/cylinder`.

## Why one solver is not enough

A run without a mixture builds one solver from one case. The solver holds the case's physics parameters (and so the relaxation time),
lattice, collision, boundaries, obstacles and grid. A mixture would roll every sample out with those of the first
case. The three reference problems differ in all of these:

|                     | Sod subsonic | Sod transonic | Cylinder    |
| ------------------- | ------------ | ------------- | ----------- |
| lattice shift in x  | 0.057        | 0.4           | 0.55        |
| viscosity           | 0.025        | 0.0001        | from Re 300 |
| specific heat ratio | 2.0          | 1.4           | 1.4         |
| grid                | 3001 x 5     | 3001 x 5      | 500 x 300   |
| obstacle            | none         | none          | cylinder    |

Closure pretraining accepts them. Collision pretraining requires one lattice and one collision block
(`neurde/runtime/hydra/mixture.py`).

## Design: one solver per case, one set of weights

Build a solver for each case, as a single-case run does. Then point every solver's learned network at the same
module (for the closure, `solver.equilibria["G"].method`). Each solver keeps its own closure around the network,
with its own lattice and physics. A batch comes from one case already, and the trainer steps it with that case's
solver.

A probe on CPU did this with the three reference problems and `model=learned_closure_mlp_g`. One untrained network
ran one step in all three solvers, and each backward pass gave it a finite gradient. The probe scored interior cells
only, from the painted initial state. With its own weights or with shared weights, a step left NaN in some cells.
Whether a pretrained closure does the same is not checked. The probe did not use the trainer, data, compile or DDP.

Considered and not chosen: one solver that takes the relaxation time per sample. It covers only cases that differ
in the relaxation time alone, which none of the reference problems do.

## Steps

In order. Each phase leaves something that runs.

**Phase 1: pretraining a closure on cases with different lattices. Built.** `data=[sod/subsonic,sod/transonic]`
pretrains. `neurde/training/case_models.py` builds a closure for each case around one network, a sample states its
case, and each case has its own equilibrium reconstructor. A member carries its physics and lattice blocks, which is
all a closure is built from. A closure run on a routed sample gives the same numbers as a single-case run of that
case. Not covered: the cylinder, a GPU run, `torch.compile`, mixed precision. Training snapshots show the first case
only.

**Phase 2: solver training. Built.** `train_solver` takes `data=[a,b]`. `build.py` builds one solver for each member
from its whole case block, on the grid of its dataset, and `CaseModels` ties their learned closures. A routed batch
gives the loss and gradients of a single-case run of its case. The saved weights load on either case. A learned
collision is refused. Not covered: rollout accuracy, several GPUs, the flop estimate of a mixture whose grids differ
(it reads the first case).

**Phase 3: the cylinder.** Add it to the mixture. It brings a second grid size, another boundary set and an obstacle.

**Training from datasets. Built.** Every training task takes `data=[…]` and no `case=`, and reads each case from
the `config.yaml` of its dataset (`neurde/runtime/hydra/recorded_case.py`). `eval` still takes `case=`.

**Later, and separate.** Train across several ranks.

## Out of scope for the first version

- **Several ranks.** The mixture sampler refuses a distributed run ([mixture_limits.md](mixture_limits.md)). The
  first version runs on one GPU.
- **Surrogates** (`train_surrogate`).

## Decisions for the authors

- **Network width.** The pipeline uses 4x32 layers for the subsonic and cylinder cases and 4x64 for the transonic
  one. A mixture has one network.
- **Loss across cases.** A pooled mean favours the case whose target varies most
  ([loss_weights_and_pooled_mixture_loss.md](../issues/loss_weights_and_pooled_mixture_loss.md)). The weight of the
  total variation term depends on the grid, and the pipeline turns it on for some cases only.
- **One curriculum.** The pipeline gives each problem its own horizons, epochs and learning rate. A mixture has one.
- **Whether one closure fits all three.** The code can share the weights. It does not follow that one network
  reaches the accuracy of three. Start with the two shock tubes and compare with their single-case runs.

## To check when built

- Resuming a mixed run.
- A learned collision that reads a population, so its shape depends on the velocity set.
- Conditioning in a rollout: a model input that is a case parameter must read the parameter of the solver's own case.
- Memory: the micro-batch plan is measured on one grid, and the cylinder holds about ten times the cells of a shock
  tube.

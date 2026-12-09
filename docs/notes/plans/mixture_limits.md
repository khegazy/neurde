---
kind: plan
area: training
status: open
opened: 2026-10-15
---

# Limits of mixed pretraining

**Status:** open (2026-10-15). What `data=[a,b]` does is in [docs/config/index.qmd](../../config/index.qmd); this lists what it
does not, and what has not been tried.

## Not supported (refused or absent)

- **Across ranks.** `get_dataloader` raises `NotImplementedError` for a mixture when distributed: a batch is cut from one case, so
  the distributed samplers (which stride the index space) cannot be used as they are. Needs per-rank batches from one case and
  the per-case results all-reduced (`evaluate_groups` already reduces each group).
- **Physical units.** A mixture requires equal cell size, step and units; in physical units a different grid has different
  conversion factors, which the dataset and sample treat as one set. Lattice-unit mixtures with different cell counts work.
- **Solver training** ([solver_training_on_a_mixture.md](solver_training_on_a_mixture.md)).
- **A case with fewer samples than a batch** is refused by the samplers.

## Not tried

- **Closure (`train_learned_closure`) mixtures on real data.** Only stability was run on the real rollouts; the closure path is covered by
  unit tests. A closure's reference equilibrium is rebuilt per member from the member's own physics (the data handler gives each
  member its `physics_config`), which has a test only through the reconstruction path, not a mixed closure run.
- **Resuming a mixed run.** `resolved_config.yaml` records `data` and `mixture`; the sampler's resume offsets are tested; the
  two together are not.
- **`mixture_weights` on real data.** Tested on tiny rollouts only.

## Reporting gaps

- Only the validation split is reported per case; the train loss and the test split are not.
- The 999 validation samples a 10000-step case offers are consecutive frames, so the effective sample size is smaller than the
  count; `valid_samples_per_dataset` thins them evenly in time, not by decorrelation time.
- The run directory and tracker name come from the first case (`+N` is appended to the tracker name).
- The loss that checkpoints and the scheduler read is the pooled mean ([loss_weights_and_pooled_mixture_loss.md](../issues/loss_weights_and_pooled_mixture_loss.md)).

## Cost

Each validation of a case reads up to `valid_samples_per_dataset` samples; at 256^2 and 512^2 float64 a sample is 5 to 19 MB of
populations, so validation is read-bound and grows linearly with the number of cases (measured: about 3 s per case at 999
samples). Persistent data workers are no longer one pool per case, but a very large number of cases would still want
a cap on the samples per validation as a whole rather than per case.

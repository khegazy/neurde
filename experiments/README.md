# Experiments

One directory per paper: everything needed to reproduce it, and nothing machine-specific.

```text
experiments/<paper>/
    pipeline.yaml    the stages (grids of runs that wait on one another) of the paper
    simulate.yaml    one of its runs, step by step: the blocks each step is about
    pretrain.yaml
    train.yaml
    eval.yaml
    README.md        what it runs and how
    tables.py ...    what turns its runs into its tables and figures
```

The physics a paper runs lives in `simulations/` (one base case per problem; the paper states what
varies), the learned models in `models/`, the presets in `configs/`. The machine is the `launch=`
preset and `paths.data_root`. A pipeline is run with

```bash
python -m neurde.campaigns.grid.run experiments/<paper>/pipeline.yaml launch=<preset> ...
```

`simulate.yaml`, `pretrain.yaml`, `train.yaml` and `eval.yaml` show one run of the paper step by
step, instead of opening the simulation, the model, the recipe and the presets it is composed from.
Each file names the presets it selects, writes out the blocks its step is about, and inherits the
rest from [`configs/base.yaml`](../configs/base.yaml). Each is a Hydra config of its own, and the
command line goes on top of it:

```bash
python -m neurde.apps.train --config-dir experiments/<paper> --config-name train launch.device=cpu
```

The files are examples to read and to start from. A campaign composes its runs from the presets.
`python scripts/experiment_examples.py` generates them from the pipeline, and a test fails when one
is stale or composes to something other than its pipeline point. What the pipeline hands a run when
it launches it (the weights of an earlier step) is named at the top of the file.

See [`docs/campaigns/grids.qmd`](../docs/campaigns/grids.qmd) for the pipeline format and
[`tests/experiments/`](../tests/experiments/) for what is checked of every pipeline (each point
composes, and what a stage reads is what an earlier stage writes).

| Paper                                                         | Directory                                  |
| ------------------------------------------------------------- | ------------------------------------------ |
| Neural Equilibria for Long-Term Prediction (arXiv:2501.06933) | [`neural_equilibria/`](neural_equilibria/) |

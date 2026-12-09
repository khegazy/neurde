# Experiments

One directory per paper: everything needed to reproduce it, and nothing machine-specific.

```text
experiments/<paper>/
    pipeline.yaml    the stages (grids of runs that wait on one another) of the paper
    train.yaml       one representative run of it, flat: every value written out
    README.md        what it runs and how
    tables.py ...    what turns its runs into its tables and figures
```

The physics a paper runs lives in `simulations/` (one base case per problem; the paper states what
varies), the learned models in `models/`, the presets in `configs/`. The machine is the `launch=`
preset and `paths.data_root`. A pipeline is run with

```bash
python -m neurde.campaigns.grid.run experiments/<paper>/pipeline.yaml launch=<preset> ...
```

`train.yaml` is the single file to read to see what a run of the paper is made of, instead of
opening the case, the model, the recipe and the presets it is composed from. It is a Hydra config
of its own, and the command line goes on top of it:

```bash
python -m neurde.apps.train --config-dir experiments/<paper> --config-name train launch.device=cpu
```

It is generated from the pipeline by `python scripts/flat_run.py` (the point it writes is named in
the script), and a test fails when it is stale or composes to something other than that point.
What the pipeline hands a run when it launches it (the weights of an earlier stage, a dataset a
stage wrote) is named at the top of the file and given on the command line.

See [`docs/campaigns/grids.qmd`](../docs/campaigns/grids.qmd) for the pipeline format and
[`tests/experiments/`](../tests/experiments/) for what is checked of every pipeline (each point
composes, and what a stage reads is what an earlier stage writes).

| Paper                                                         | Directory                                                |
| ------------------------------------------------------------- | -------------------------------------------------------- |
| Learning the Entropic Relaxation (NeurIPS 2026)               | [`entropic_learned_closure/`](entropic_learned_closure/) |
| Neural Equilibria for Long-Term Prediction (arXiv:2501.06933) | [`neural_equilibria/`](neural_equilibria/)               |

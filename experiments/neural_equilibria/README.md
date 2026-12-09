# Neural Equilibria

_Neural Equilibria for Long-Term Prediction of Nonlinear Conservation Laws_ [@LaraBenitez2025].

- `pipeline.yaml`: the shock tubes (subsonic, transonic) and the cylinder at Mach 1.8, LB+learned closure in
  its two training stages, and the baselines: the polynomial g^eq, the Corbetta collision
  (`model=corbetta`) and the FNO (48 runs).
- `train.yaml`: one of its runs, flat (the closure of G inside the solver on the subsonic shock
  tube): every value written out, runnable on its own.

```bash
python -m neurde.campaigns.grid.run experiments/neural_equilibria/pipeline.yaml \
    launch=perlmutter_regular paths.data_root=$SCRATCH/neurde-data --dry-run
```

```bash
python -m neurde.apps.train --config-dir experiments/neural_equilibria --config-name train \
    launch.device=cpu weights.G=<run directory of the pretrain stage>
```

The stages, what they write, and what the paper states that the repository does not reproduce:
[`docs/experiments/neural-equilibria.qmd`](../../docs/experiments/neural-equilibria.qmd).

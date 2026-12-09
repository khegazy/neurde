---
kind: plan
area: repository
status: partial
opened: 2026-11-12
---

# Paper directories under `experiments/` and one campaign executor

**Status:** the physics cases live in `simulations/` (`case=<group>/<case>`, `case.group`), the
grid and pipeline campaigns are built (`docs/campaigns/grids.qmd`), and the first paper directory
is `experiments/entropic_learned_closure/` (`docs/experiments/entropic-learned-closure.qmd`). What this note still
holds: the other papers' directories, and the rest of the layout below.

Reproducing a paper should mean opening one directory. Campaigns that generate data, tune or
scale models are grouped today by kind (`campaigns/sweep/`, `campaigns/scaling/`), not by the
work they serve.

## Layout

```
simulations/             # the physics cases: <group>/<case>.yaml + initialize.py
models/                  # reusable learned components (model=<name>)
configs/                 # composable presets
experiments/
  paper_1/
    README.md            # what it reproduces, cost, pinned neurde tag
    pipeline.yaml        # ordered stages (grids), each waiting on points of another
    campaigns/           # dataset grid, hpo, scaling: concrete, case filled in
    models/              # model variants specific to this paper
    figures/             # scripts that make its figures from the outputs
```

`launch=` presets, `paths.data_root` and Slurm settings stay machine-level, outside a paper
directory, so a paper runs on any machine.

## Decisions

- `models/` stays the reusable library; a paper's `models/` holds only variants specific to it
  (`stability_paper_entropy_root_deq` is one already).
- Top-level `campaigns/` splits into generic templates (examples) and concrete campaigns, which
  move into the paper directories.
- A paper is a pipeline of campaigns (generate data, tune, scale, evaluate, figures), so the
  stage list is an ordered list of grids whose points wait on points of earlier stages
  (`after:` with `stage`, `chain`, `link`), not a DAG language.

## Campaign generalisation: what is left

`neurde/campaigns/grid` plans a design of overrides (product, zipped keys, explicit points,
exclusions), composes each point, records the manifest with the dataset directory of a simulate
point, and launches the points not yet run: sequentially on a local launch, one Slurm job per
point on a Slurm launch, skipping a simulate point whose dataset is complete
(`docs/campaigns/grids.qmd`). A point of a case with `discretization.optimal` derives its own
grid at planning (the app runs where the plan runs, into the point's preprocessing directory).
A pipeline is a list of such grids whose points wait on points of earlier stages: by a match
on shared keys, along a chain over one axis, optionally restricted to the head of each chain,
with the run directory of the point waited on handed to an override key (`weights.solver`);
Slurm submits with `afterok` on the jobs, a local launch runs in order and blocks what waits on
a failure. `neurde/campaigns/common/launchers.py` holds the trial launcher both the grid and the
sweeps use. What a paper's pipeline still needs:

- Three builders of the machine submit command exist: `neurde/runtime/slurm/submit.py`
  (`build_submit_command`, used by `neurde.runtime.slurm.chain`), `TrialRunner._slurm_command`
  (from the composed `launch.slurm` block) and `_build_submit_command` in
  `scripts/campaigns/scaling/submit_scaling_campaign.py` (from the manifest's `LauncherConfig`).
  They differ in where the resources come from; one of them should remain, with the scaling
  script and its `CampaignManifest` calling the launcher.
- A point is one job; a job array is not used. Nothing caps the jobs in the queue, and the campaign
  does not ask `squeue`, so a job that left the queue without a result stays `submitted` until
  `--resubmit`.
- No Sobol/LHS sampler.

## No external workflow system

The campaign executor stays Neurde's own; none of the systems OLCF lists for Frontier
(<https://docs.olcf.ornl.gov/software/workflows/index.html>) is adopted.

- Ensemble Toolkit needs MongoDB and RabbitMQ services on Slate and runs from a login node;
  Radical Pilot is the pilot runtime under it; Swift/T is its own dataflow language.
- Parsl (pip-installable, a `SlurmProvider`, `bash_app` around a CLI call) would replace only
  the trial launcher. The grid planner, the manifest and skip-done stay Neurde's, because only
  Neurde computes the identity key, and Parsl's task memoization would duplicate it. It needs a
  `Config` per machine (Frontier, Perlmutter, local); OLCF's list does not cover Perlmutter.
- The one thing a pilot runtime does that per-run `sbatch` does not is pack many small tasks
  into one allocation. A Frontier node has 8 GCDs, so a grid of single-GPU simulations, each
  its own job, leaves most of a node idle. Whether `slurm_scripts/submit_frontier.sh` already
  packs runs is not read. Packing with `srun` job steps inside one allocation is tried before
  Parsl; Parsl is tried only if the packed grid still wastes the node.
- Snakemake (DAG, skip-done from output files, Slurm executor plugins) is the one outside tool
  that would take over real work. It needs a second specification language and identity-keyed
  `rollout.h5` paths computed by importing neurde in the Snakefile.

## First paper: entropic learned closure

The pipeline the first paper dir has to express (Lara Benitez, Hegazy et al., "Learning the
Entropic Relaxation", NeurIPS 2026; the paper, not the repo's case files, is the reference
where they differ):

| Stage                                                                           | Task                          | Fan-out                             | Depends on                                                    |
| ------------------------------------------------------------------------------- | ----------------------------- | ----------------------------------- | ------------------------------------------------------------- |
| ELBM reference, 512^2                                                           | `simulate`                    | case (DPSL-50K, DPSL-100K, TGV-50K) | none                                                          |
| ELBM at the alpha-pretraining grid (128^2 TGV, 256^2 DPSL-50K, 384^2 DPSL-100K) | `simulate`                    | case                                | none                                                          |
| ELBM baselines at 128^2 .. 16^2                                                 | `simulate` / `numerical_eval` | case x N                            | none                                                          |
| Box-filtered reference                                                          | `coarse_grain`                | case x N                            | reference                                                     |
| Stability pretraining                                                           | `train_stability`             | case x seed (4)                     | the alpha-grid simulation                                     |
| Solver rollout training                                                         | `train_solver`                | case x seed x N                     | filtered data at N; the model at 2N of the same case and seed |
| FNO baseline                                                                    | `train_surrogate`             | DPSL-50K, 256^2                     | filtered data at 256^2                                        |
| Forecast metrics, t0 = 0 and t0 = T/2                                           | `eval_solver`                 | case x seed x N                     | the model at N                                                |
| Tables (mean and std over seeds), figures                                       | aggregation                   |                                     | all evals                                                     |

What it asks of the executor beyond the grid (the pipeline executor now covers the chain,
the `first_of` head, `simulate`, `coarse_grain`, training and evaluation stages, per-stage
launch presets, and `launch.slurm.repeat` for stages that outlive one job; what is left is the
aggregation and the per-stage cost):

- A chain along an axis: the solver at N starts from the checkpoint at 2N, finest to
  coarsest, per (case, seed). Grid lists are ragged per case (TGV 128 to 16, DPSL-50K 256
  to 16, DPSL-100K 384 to 16). Sketch: `chain: N` over the ordered values plus a `link`
  template that puts the predecessor's run directory into an override
  (`training.from_checkpoint=...`).
- Stages that outlive one Slurm job (the paper resumes long stages over consecutive jobs):
  submission through `neurde.runtime.slurm.chain repeat`.
- Per-stage launch presets (learned closure trained on Frontier, the FNO on Perlmutter).
- Aggregation over seeds from the manifests and the eval outputs, and the per-stage cost
  (node-hours, steps) the paper reports.
- Walrus is outside Neurde; if it arrives it is an optional dependency, and a stage of it is
  skipped when the extra is not installed.

## Order

1. The scaling submit script moves onto the shared launcher.
2. The other papers (the MHD ladder, the cylinder scaling) get their directories, and the concrete
   campaigns under `campaigns/` move in; a paper's `models/` needs Hydra to add
   `experiments/<paper>/models/` to the search path (not probed): the entropic paper uses the
   library models.
3. `tests/experiments/test_pipelines.py` already composes every paper's pipeline and checks that
   each stage reads what an earlier one writes; it grows to the campaigns and models of the other
   papers.

## Open

- The paper directories need Hydra to add `experiments/<paper>/models/` to the search path;
  `experiment=<paper>` selecting it is the likely spelling, not probed.
- Reproducing an old paper after a schema change or a `physics_hash` change: a contract test
  keeps the configs valid, but identity keys of old data move with the hash. A git tag per
  paper is the fallback for exact reproduction.
- What `figures/` and the paper-related `scripts/` hold and which paper each belongs to.

## Not verified

The grid campaign was run on CPU with `testing/minimal` (local launch, two points, a rerun that
launched nothing, a second grid that found the first one's dataset complete) and its Slurm path
through a fake `sbatch`; no real Slurm submission was made. Parsl, EnTK, Radical Pilot and
Swift/T were read from OLCF's pages only (which still name Summit in places).

---
kind: plan
area: release
status: open
opened: 2026-12-07
---

# Moving the repository to the `neurde` repo of an organization: what still says `kinet`

The package, the command line, the environment variables, the config and the docs say
`neurde`. The strings below still name the old repository, because they point at
something that exists only under the old name. This note lists each one, the value it
takes after the move, and how to check that nothing is left. The new
repository is `khegazy/neurde`.

Every `kinet` that is not part of the words `kinetic`, `kinetics` or `kinetically` is
`neurde`, except the entries in sections 1 to 3.

## 1. Repository addresses in the files

| Where                                                       | Now                                                           | After the move                                               |
| ----------------------------------------------------------- | ------------------------------------------------------------- | ------------------------------------------------------------ |
| `pyproject.toml`, `[project.urls]` `repository`             | `https://github.com/khegazy/kinet`                            | `https://github.com/khegazy/neurde`                            |
| `pyproject.toml`, `documentation`                           | `https://khegazy.github.io/kinet/`                            | the address of the site (section 2)                          |
| `pyproject.toml`, `changelog`                               | `https://github.com/khegazy/kinet/blob/main/CHANGELOG.md`     | `https://github.com/khegazy/neurde/blob/main/CHANGELOG.md`     |
| `docs/_quarto.yml`, `repo-url` and two navbar links         | `https://github.com/khegazy/kinet[/tree/main/docs/notes]`     | the same paths under `khegazy/neurde`                          |
| `docs/index.qmd`, "Source on GitHub"                        | `https://github.com/khegazy/kinet`                            | `https://github.com/khegazy/neurde`                            |
| `README.md`, "Theory site" row                              | `https://khegazy.github.io/kinet/`                            | the address of the site (section 2)                          |
| `README.md`, install block                                  | `git clone https://github.com/khegazy/kinet.git && cd neurde` | `git clone https://github.com/khegazy/neurde.git && cd neurde` |
| `AGENTS.md`, the rule for links to notes                    | `https://github.com/khegazy/kinet/blob/main/docs/notes/...`   | the same path under `khegazy/neurde`                           |
| `docs/references.bib`, entry `Neurde2026`, `url`            | `https://github.com/khegazy/kinet`                            | `https://github.com/khegazy/neurde`                            |
| About 250 `.../blob/main/...` links in docs pages and notes | `https://github.com/khegazy/kinet/blob/main/...`              | `https://github.com/khegazy/neurde/blob/main/...`              |

The links in the last row are in 87 files. Twenty of them are in `docs/notes/`, and the
others are mostly pages of `docs/kinetic-theory/`, `docs/lattice-boltzmann/`,
`docs/utils/`, `docs/tutorials/`, `docs/units/` and `docs/finite-volume/`.
`pyproject.toml` names a `CHANGELOG.md` that the repository does not hold.

List every occurrence, with a dry run before any replacement:

```bash
git grep -n -I -E 'github\.com[/:](khegazy|alexk101)/kinet|khegazy\.github\.io/kinet'
```

Replace them with one command, after the list has been read and the address of the
site is known:

```bash
git grep -l -I -E 'github\.com[/:](khegazy|alexk101)/kinet' \
  | xargs sed -i -E 's#github\.com([/:])(khegazy|alexk101)/kinet#github.com\1khegazy/neurde#g'
```

GitHub redirects the old repository address to the new one after a transfer or a
rename. The redirect ends when someone creates a repository of the old name. The
links in the files do not depend on it after this step.

## 2. The documentation site

The workflow `.github/workflows/docs.yaml` deploys `docs/_site` to Cloudflare Pages
with `projectName: "kinet"`. That project, its domain and the two secrets belong to
the personal Cloudflare account of the current maintainer. No file of the repository
names the domain. The README and `pyproject.toml` give a `github.io` address, which
does not match a Cloudflare deployment. The coworker who makes the public repository
sets up its own Cloudflare project and secrets. The maintainer's account stays as it
is, and its secrets do not move.

The Cloudflare guide for this set-up is
[Use Direct Upload with continuous integration](https://developers.cloudflare.com/pages/how-to/use-direct-upload-with-continuous-integration/).
The related pages are
[Direct Upload](https://developers.cloudflare.com/pages/get-started/direct-upload/)
and [Custom domains](https://developers.cloudflare.com/pages/configuration/custom-domains/). The guide covers creating the Pages project,
the API token and the GitHub secrets. This note does not repeat it. The workflow here
is a Direct Upload one, because it renders the site itself and uploads `docs/_site`.
The Git integration of Pages is not used.

What the guide leaves to the repository:

1. **Project name.** Put the name of the new Pages project in `projectName`, or in a
   repository variable that the workflow reads.
2. **Secrets.** Add `CLOUDFLARE_API_TOKEN` (permission "Cloudflare Pages: Edit") and
   `CLOUDFLARE_ACCOUNT_ID` to the new repository, as the guide says. The workflow
   also reads `GITHUB_TOKEN`, which Actions provides.
3. **The action.** The workflow uses `cloudflare/pages-action@v1`. Cloudflare marks
   that action as deprecated and points to `cloudflare/wrangler-action`, whose
   `command` is `pages deploy docs/_site --project-name=<name>`. The guide above shows
   the current form. Change it in the same pull request, so that the first deployment
   from the new repository uses the maintained action.
4. **Domain.** Add the custom domain of the project in the Cloudflare dashboard, or
   use the `<project>.pages.dev` address. Put the address in `pyproject.toml`
   (`documentation`) and in the README row "Theory site".
5. **First deployment.** Run the workflow by hand with `full` set, so that the site
   renders every page, and open the site to check the links of section 1.

## 3. Git remotes

The checkouts of the developers point at the old repositories.

| Remote     | Now                                     | After the move                         |
| ---------- | --------------------------------------- | -------------------------------------- |
| `origin`   | `git@github.com:alexk101/kinet.git`     | `git@github.com:khegazy/neurde.git`    |
| `upstream` | `git@github.com:khegazy/kinet.git`      | `git@github.com:khegazy/neurde.git`    |
| `randy`    | `git@github.com:randyharsuko/kinet.git` | the fork keeps its own name             |

After the move, each developer runs `git remote set-url <name> <new address>` for
each remote that they keep. A fork keeps its own name.

## 4. What each machine needs

These changes touch no file of the repository. Each developer and each cluster
checkout makes them once.

- **Package.** The installed distribution is `neurde`, and `kinet` is a different
  name. In an environment that held the old one, run `uv pip uninstall kinet`, then
  `uv sync` (with the extras of the machine) and `uv pip install -e .`.
- **Environment name.** `environment.yaml` and `.envrc` name the conda environment
  `neurde`. An existing environment called `kinet` is not renamed by anything.
- **Environment variables.** Each `KINET_*` variable is `NEURDE_*`: `NEURDE_PROJECT`,
  `NEURDE_RUN_DIR`, `NEURDE_RESUME_FROM`, `NEURDE_ROOT`, `NEURDE_CONFIGS_DIR`,
  `NEURDE_MODELS_DIR`, `NEURDE_SIMULATIONS_DIR`, `NEURDE_CACHE_DIR`,
  `NEURDE_COMPILE`, `NEURDE_COMPILE_CACHE_ROOT`, `NEURDE_LOG_COLOR`,
  `NEURDE_CONSOLE_FMT`, `NEURDE_CONSOLE_DATEFMT`, `NEURDE_NVTX`, `NEURDE_OFFLINE`,
  `NEURDE_IMPORT`, `NEURDE_DISABLE_SIGNAL_HANDLER`, `NEURDE_STRICT_DEV_PARTITION`,
  `NEURDE_COARSE_FILE`, `NEURDE_POROSITY_TRAJECTORY` and the `NEURDE_SOFT_GATES*`
  switches. Look in `~/.bashrc`, `~/.config/fish/`, `.envrc` files, Slurm
  wrapper scripts and job templates for `KINET_`.
- **Hydra search-path schemes.** `configs/config.yaml` uses `neurde-simulations://`
  and `neurde-models://`. A project made by `kinet init` holds a copy of that file
  with the old schemes. Rename them there, or run `neurde init` into a new directory
  and copy the cases and models over.
- **Tracking.** The launch presets in `configs/launch/` set the W&B `project` to
  `neurde`. Runs logged under the project `kinet` stay under that name in W&B and
  MLflow.
- **Directories on the clusters.** Paths in the docs (`$SCRATCH/neurde-data`,
  `$SCRATCH/neurde-runs`) are the new names. Directories that exist under the old
  names keep them. Move them or pass `paths.data_root` and `run_root`.

## 5. Files written before the rename

The rename changes the digest of a run's identity key, and it changes the tags of
two config blocks:

- the learned closure config (`LearnedClosure`, formerly the NeurDE closure),
  its models `models/learned_closure_mlp_{f,g,mhd}` and the model type
  `learned_closure`;
- the stabilizer tag `neurdeq`, now `native_deq`.

A dataset under `datasets/<group>/<case_id>/<identity_key>/` keeps the old key, so the
new code does not find it. Generate it again, or move the directory to the new key
(`neurde.context.identity.Identity.key` computes it).

The repository holds no test that loads a checkpoint or a rollout file that the old
code wrote. Before the first run on old files, load one rollout and one checkpoint
of each learned component (closure, stabilizer, solver) and run a short
`train_solver` and `eval`. Report what works and what does not in the pull request of the move.

## 6. Code and projects outside the repository

- Code that says `import kinet`, `kinet.apps.*` or `kinet init` says `neurde`.
- A plugin package that registers with the entry-point group `kinet.plugins` uses
  `neurde.plugins`. The `plugins:` list of a project's `configs/config.yaml` names
  importable modules, so it changes only where a module is named `kinet…`.
- A script that composes `case=…` with `model=neurde_mlp_g` uses
  `model=learned_closure_mlp_g`. The campaign specs, the pipelines of
  `experiments/` and the `simulations/` presets are already changed.

## 7. Release

`[project] version` of `pyproject.toml` is 0.1.0. The rename breaks the public API
(`neurde.api.*`, `neurde.public.PUBLIC_API`). The version policy of `AGENTS.md`
allows that in a minor release before 1.0. Decide the number, tag it, and add the
`CHANGELOG.md` that `pyproject.toml` names. After a bump, run `uv sync` again so
that the installed metadata agrees (`tests/contracts/test_version.py`).

## 8. What stays as it is

- The words `kinetic`, `kinetics` and `kinetically`, and the names built on them
  (`KineticSolver`, `kinetic_method`, `neurde/kinetic/`): they name the physics.
- `JALB-epsilon/NeurDE` in `docs/notes/research/learned_closure_speed_benchmark.md` and
  `neurde/evaluation/metrics/pointwise.py`: the repository of the published method.
- The title of the paper in `docs/references.bib` that names the method.

## Check that the move is complete

```bash
# No old name outside the three words of section 8. Expect no output. This note
# names the old values, so the command leaves it out. Delete the note after the move.
git grep -n -I -P 'kinet(?!ic)|Kinet(?!ic)|KINET(?!IC)' \
  -- . ':!docs/notes/plans/repository_move_to_neurde_org.md'

uv sync && uv pip install -e .
python scripts/public_snapshot.py --check
python -m neurde.apps.check case=testing/minimal task=simulate check_yes=true
make test
```

Then confirm that the CI workflows pass on the new repository, that the site renders
at the address in the README, and that `pip install` of the new repository gives a
`neurde` distribution whose `neurde init <dir>` writes a project that runs.

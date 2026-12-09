# Tests

This file is the contract for everything under `tests/`. It is enforced by
`tests/contracts/test_suite_policy.py`; a rule that is not enforced there yet is
still a rule.

## Layout

`tests/<path>` mirrors `neurde/<path>`: a test for `neurde/solver/lbm/solver.py`
lives in `tests/solver/lbm/test_solver.py`. Cross-cutting directories:

| Directory                         | Role                                                                                                                                                                                                        |
| --------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `tests/support/`                  | The **only** shared construction layer: composed cases, solvers, fields, physics, lattices, assertion helpers, Hypothesis strategies, and the blessed fakes for external systems. No test logic lives here. |
| `tests/contracts/`                | Policy tests that enforce this file.                                                                                                                                                                        |
| `tests/simulations/`              | Per-case compose + short-rollout smokes: the one place every case under `simulations/` is composed and stepped.                                                                                             |
| `tests/apps/`, `tests/campaigns/` | The Hydra entry points and the campaign tooling (they also mirror `neurde/apps`, `neurde/campaigns`).                                                                                                         |
| `tests/mesh_editor/`              | The mesh editor under the repo-level `mesh_editor/`.                                                                                                                                                        |
| `tests/experiments/`              | The paper directories under the repo-level `experiments/`: each pipeline composes and reads what it writes, and the table scripts.                                                                          |
| `tests/distributed/`              | Multi-process suites; opt-in by marker.                                                                                                                                                                     |

The set above is `suite_scan.CROSS_CUTTING`. Nothing else may sit at the top of
`tests/` except `conftest.py` and this file, and no directory may be empty (a
`__pycache__` alone does not count).

Tooling under `scripts/` has no directory of its own. A script with logic worth a test
is imported as `scripts.<name>` and its test sits beside the tests of the code it
exercises: `tests/context/test_identity_keys_script.py` for `scripts/identity_keys.py`,
`tests/solver/finite_volume/test_finite_volume_probes.py` for `scripts/finite_volume_probes/`. The policy tests do
not scan `scripts/`.

## Rules

1. **Build the real object.** No `MagicMock`, `Mock`, `create_autospec`,
   `SimpleNamespace`, hand-rolled stand-in classes, or dict stand-ins for any
   neurde-owned type (solver, solver, context, physics, parameters, fields,
   lattice, discretization, recorder, tracker adapters, …). Fakes are allowed only
   at external boundaries — W&B / MLflow, Slurm, MPI, the wall clock, the network —
   and only the ones defined in `tests/support/externals.py`. Patching a `neurde.*`
   object (`mock.patch`, `monkeypatch.setattr`) is the same offence; the externals
   module is the one place that may patch.
2. **One construction path.** Compose with `tests.support.compose_case`; build with
   `tests.support.build_solver` / `build_finite_volume` / `solver_for` / `fields_for` /
   `physics_for` / `lattice`. A test module may not define a module-level
   `_build_*`, `_make_*`, `_solver`, `_fields`, `_lattice`, `_context`, `_physics` or
   `_run` helper that duplicates one in `tests/support`; extend `tests/support`
   instead.
3. **Public surface only.** No `from neurde.x import _private` and no `obj._private`
   / `getattr(obj, "_private")` reads from a test body. When a test genuinely needs an internal, `tests/support`
   exposes an accessor with a docstring saying why.
4. **No production code exists for tests.** `neurde/` has no `*_for_testing` /
   `*_for_tests` symbols, no `Typed | Mapping` parameter unions whose only Mapping
   caller is a test, and tests do not call `as_mapping()` / `model_dump()` /
   `to_dict()` to reach a field that the typed object exposes as an attribute.
   If a typed object is awkward to build, extend `tests/support`, not `neurde/`.
5. **Every test asserts visibly.** At least one `assert`, `pytest.raises`,
   `pytest.warns` or `torch.testing.assert_close` appears in the test function
   body itself; helpers may add more but may not be the only check.
6. **One behavior per test; the name states it.** Parametrize instead of
   copy-pasting; split a file that exceeds ~500 lines by behavior, not by fixture.
7. **CPU + float64 is the default fixture.** `gpu`, `slow`, `distributed`,
   `compile` and `property` are markers. No `if torch.cuda.is_available()` or
   platform branches inside a test body.
8. **`importorskip` only for optional extras** declared under
   `[project.optional-dependencies]` in `pyproject.toml` — never for a core
   dependency.
9. **No `skip` / `skipif` without a reason that names a note** under `docs/notes/`
   (`pytest.skip(...)` in a test body included).
   A known defect is `xfail(strict=True, reason="docs/notes/issues/<file>.md")`.
10. **Timing.** A test over 5 s carries `@pytest.mark.slow`; CI runs
    `-m "not slow and not gpu"`.
11. **Property tests for algebraic invariants of pure functions** (unit
    conversions, moment / transform identities, lattice facts, config parsing)
    use `hypothesis` + `hypothesis-torch`, with strategies imported from
    `tests/support/strategies.py` only. Solver / rollout behavior stays
    example-based. Property tests use the shared settings profiles registered in
    `tests/conftest.py` (`dev` default, `ci` in CI, `thorough` on demand); the only
    per-test override is `max_examples`.

## Running

```bash
uv run pytest                                  # default: not slow, not gpu
uv run pytest -n auto --dist worksteal         # in parallel (`make test`): ~40 s on 16 cores
uv run pytest -n auto --dist worksteal --cov   # + branch coverage of neurde/, misses listed
uv run pytest -n auto --dist worksteal --cov -m "not gpu"
                                               # + the slow tail: only the slow pipeline
                                               # smoke runs the apps (`neurde/apps/*`) as
                                               # subprocesses (measured: `patch = subprocess`)
make test-slow                                 # the slow tail: 8 workers x 4 threads
HYPOTHESIS_PROFILE=thorough uv run pytest -m property
uv run pytest tests/contracts                  # just the policy
```

### What a run does to the process

`tests/conftest.py` (`pytest_configure`, with `tests/support/session.py`) sets up the
process once, because two facts about the machine would otherwise decide what a test
computes and how long it takes:

- **One torch thread per xdist worker.** torch sizes its pool to the machine, so 32
  workers on 16 cores spawned ~500 threads and the suite took 465 s instead of 40 s.
  A serial run keeps torch's default. Set `OMP_NUM_THREADS` or `MKL_NUM_THREADS`
  yourself to size the pools differently (`make test-slow` does); either one disables
  the pin.
- **The GPU is hidden** (`CUDA_VISIBLE_DEVICES=""`) unless `-m` selects `gpu` tests.
  A test that states no device falls through to `cuda` when one is visible, so on a
  GPU machine it ran a code path CI never does. The suite is a CPU suite.

`--dist worksteal` rather than `loadfile`: `loadfile` keeps a file on one worker, so
the largest file bounds the run (`test_case_smokes` alone was half of it). It means a
test cannot rely on another in its file having run: share state through a fixture.

## Changing the policy

Edit this file and `tests/contracts/test_suite_policy.py` in the same change. Every
policy test is a direct assertion that its scanner returns no offenders, and it fails
on the first run with the full list. There is no allowlist.

A new rule that lands with legacy offenders re-introduces a baseline **for that rule
only**, in the PR that names the slice driving it to zero; the PR removes the baseline
again when the slice lands. The mechanism (a per-rule `baseline/<rule>.txt` read by a
`_ratchet` helper that failed on new offenders and on stale entries) is gone from the
tree and from this branch's history (squashed into #276). It survives on
`origin/refactor/tests` for as long as that branch does
(`git show 24aec1bcb^:tests/contracts/test_suite_policy.py`). Keep no dead copy of it.

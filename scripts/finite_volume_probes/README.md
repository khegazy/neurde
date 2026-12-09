# Finite-volume step probes

Observer-based probes of the finite-volume step. Each runs a case in-process through the
normal solver and logger (so `runtime_logging` progress lines appear) and reads the
step through `solver.observer` (`neurde/solver/finite_volume/diagnostics/observer.py`), never by patching a method.

Run from the repo root with `PYTHONPATH=.`. `CASE` is `group/case_id`, `STEPS` the
accepted steps (`0`: to the case's `t_end`), further arguments are Hydra overrides.
Every script takes `--device`, `--every-n`, `--compare`, `--save` (or the environment
variables below).

| Script               | Reads                                                                                                  | Environment                                                                                                                                  |
| -------------------- | ------------------------------------------------------------------------------------------------------ | -------------------------------------------------------------------------------------------------------------------------------------------- |
| `run_case.py`        | the rollout counters; refused trials                                                                   | `DEVICE` (default `cpu`), `EVERY_N` (progress lines, default 10; 0: none), `COMPARE=1` (L1 error against the exact reference), `SAVE=out.pt` |
| `hermite_content.py` | `after_reframe`: per-population `\|a2\|max`, `\|a3\|max`, min `f/rho`, negative nodes in a cell window | `CELLS=lo:hi` (default `392:409`), `EVERY` (default 1), plus `run_case.py`'s                                                                 |
| `face_pc.py`         | `after_face_pass`: unbridged faces and their indices, faces still iterating, rounds                    | `EVERY` (default 1), `ONLY_UNBRIDGED=1`, `MAX_FACES` (default 16), plus `run_case.py`'s                                                      |
| `plot_state.py`      | a state written by `run_case.py --save`                                                                | `python plot_state.py STATE.pt CASE OUT.png`                                                                                                 |

```bash
export PYTHONPATH=$PWD
DEVICE=cpu COMPARE=1 python scripts/finite_volume_probes/run_case.py sod/default 20
CELLS=380:420 python scripts/finite_volume_probes/hermite_content.py double_rarefaction/default 30
ONLY_UNBRIDGED=1 python scripts/finite_volume_probes/face_pc.py strong_shock/default 100
```

The refused trials of `run_case.py` carry the failed cell only because it composes the
case with `case.solver.stabilizer_telemetry=true`.

To write a new probe, subclass `run_case.PassiveObserver`, override the hooks it reads,
and call `run_case.main(observer_factory)` with a factory `(solver, logger) -> observer`
(or `run_case.run(..., observer=factory)` from code).

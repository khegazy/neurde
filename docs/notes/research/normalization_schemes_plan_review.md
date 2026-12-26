---
kind: research
area: models
status: measured
opened: 2026-12-25
---

# Review of the plan "Unit, data and feature normalization in `Normalize`"

This note reviews [normalization_schemes.md](../plans/normalization_schemes.md) (821 lines, second revision) against the
code of the worktree at `5cbe891`. Plan lines are written `L123`. Each finding is **verified** (a command was run, or the
cited lines were read) or **suspected** (an argument without a run). The scratch scripts are in
`/tmp/claude-102585/s/221762748726/scratchpad/plan_review/`, which a reboot can clear. All runs were on CPU with
torch 2.15.0. No plan step was implemented in the repository.

Three terms are used throughout. A _scheme_ is one normalization method as a class. The _pre-pass_ is the pass over a few
train batches that fits frozen statistics. The _tag_ is the note on the carrier that says which data normalization a
partition has.

## Verdict

**The plan is not fit to execute as a whole.** The scheme classes, the removal of `LearnedScale` and the split of the
chart are sound in direction. The split of the chart, which the author had not measured, is bit for bit. The data
normalization of a collision and the fit in `Normalize` cannot be built as written. These changes matter most:

1. **Redesign the data normalization of a collision (findings 1 to 5).** In place over whole partitions, it corrupts the
   run mask, the forced step, the filter and the output, and it raises no error when it does. Put it inside
   `BaseCollision.build_features`, on the variables that the config names, and restore the original tensors.
2. **Put the configs of the schemes in the config layer (finding 6).** As placed, they break the layering rule, and a
   config cannot be validated.
3. **Write out `observe`, `needs_fit` and the pre-pass (findings 7 to 9).** The property is hidden by an existing one, the
   body calls methods that `Normalize` does not have, and a dataset without a teacher scale is read twice.
4. **Keep a way to say which collisions train alone (finding 10).** `run_models.py` uses the class that the plan deletes.
5. **Drop the fourth slot (finding 13) and extend the check of the numbers (finding 11).** The named harness covers no
   fitted model, no gradient and only one learned method.

Steps 1, 3 and 4 of the order of work can go ahead once findings 6 to 13 are fixed. Steps 2 and 5 need a new design.

## Findings

### Correctness

**1. In-place data normalization destroys the run mask, so the collision computes no cell. Verified.**

- **Evidence.** `DEFAULT_CONSUMES` includes `obstacles` (`normalize.py:73-79`). The transform acts on every floating
  tensor of two or more dimensions. A recorded `fluid_mask` is a float mask of 0 and 1, read as `mask > 0.5`
  (`utils/tensor.py:340-352`). With today's batch method on a mask with 15 fluid cells of 16, the values become -3.75 and
  0.25, and `as_bool_mask` finds **0** fluid cells (`restore_and_mask.py`).
- **Why it matters.** This is the standalone training of answer 3, on any case with obstacles. No error is raised.
- **Change.** The data normalization acts on the variables that the config names as inputs, never on whole partitions.
  The plan also never mentions the two existing exclusions, `feature.excluded` (time keys) and `feature.is_normalizable`.
  State where they go.

**2. The physics of a collision reads normalized values, and the result is wrong without an error. Verified.**

- **Evidence.** I set `normalization_type = "batch"` on four collisions and called each on one carrier
  (`data_norm.py`, [Measurements](#measurements)). Newton's scale moved from 2.0 to values between 1.1 and 1.8. The
  closed-form KBC gave a `gamma` near `-1e304`. Every result was finite.
- **The plan's reason is false.** L744-L746 says "the logarithm gives `nan`". `entropy_h` clamps the populations at the
  tiny value of the dtype and replaces a non-finite sum by zero (`kinetic/entropy.py:97-106`). The failure is silent,
  which is worse than the plan says. Its second case, BGK, is right.
- **More readers than the plan lists.** `KBC.forward` computes its split before it measures (`kbc.py:380-405`), so it
  reads normalized populations under any design that normalizes on entry. The filter does too.
- **Change.** See finding 5 for the design. Correct the sentence about `nan`.

**3. A variable written inside the bracket is restored wrongly, and the plan's record cannot tell. Verified.**

- **Evidence, today's code.** `F_collided` has no statistics, so `feature_inverse` skips it. After a BGK collision under
  `batch`, `F_collided` has mean `6e-4` where it should have `0.112`, and the partition is tagged `"none"`.
- **Evidence, the plan's code.** `AppliedNorms.data` holds partitions, not variables (L401, L408). I wrote the
  pseudocode out (`proto.py`) for a variable that an earlier call saw and that the body now writes. `batch` raises
  `TypeError`, because `self.applied` is `None`. `standard` denormalizes a value that was never normalized: 0.1 comes
  back as 0.51.
- **Change.** Record the variables that a call normalized, with their original tensors. A network that writes whole
  populations (`Corbetta`) needs a stated rule, for example that `<label>_collided` is restored with the statistics of
  `<label>`. That rule is the only real use of `denormalize` for a collision, and the plan does not have it.

**4. On a forced step the collision compares normalized `F` with physical `Feq`. Verified.**

- **Evidence.** `BaseCollision.measuring` puts `state_equilibrium` in place of `Feq`, and the docstring of `forward` says
  that `normalized` does not convert it (`base_collision.py:258-309`). Inside `measuring` under `batch`, `F` had mean
  `-6e-17` and `Feq` had mean `0.111`. The plan does not mention `state_equilibrium`.
- **Change.** Any design must normalize after `measuring` has swapped `Feq`. The design of finding 5 does.

**5. Neither option of open question 1 is the right one, and the plan's own example contradicts its recommendation.
Verified, except where noted.**

- **Option (a), "restore right after `build_features`".** The order at L753-L755 puts the filter after the restore. The
  example at L581-L582 calls `self.acting_cells(fields)`, which evaluates the filter, before `build_features`. With a
  bracket that opens on entry (L663-L665), that filter and the KBC split read normalized data. Restoring by arithmetic
  also changes the physics: with one scalar per variable, about 33% of the `F` values change, and in float32 the
  departure `F - Feq` of size `1e-6` gains a relative error of 1.3%. The statistics per channel gave no change here.
- **Option (b), "refuse where `collide` runs physics".** Every learned type but `learned` runs physics in `collide`, so
  only `Corbetta` could have a data normalization. That does not meet answer 3.
- **A third option, recommended.** `BaseCollision.build_features` is the one method that every learned collision with
  features calls, and it runs inside `measuring`. Put the data normalization there:
  1. For each variable that `input_dists` and `input_observables` name, keep the original tensor.
  2. Put the normalized tensor on the carrier, and call `input_spec.build_features`.
  3. Put the original tensors back. The transform makes new tensors, so this is exact and costs no arithmetic.

  The mask, the split, the filter, the relax and the repair then read physical values. The early return of
  `is_normalized=True` stays as it is. No tag is needed inside the block.
- **What the maintainer must decide.** This does not follow his literal sequence, in which the data normalization is
  undone at the end. The plan must ask that plainly, with the evidence of findings 1 to 4.
- **Calculators.** L760-L762 is right that `Fneq = F - Feq` loses its meaning when the two are normalized separately,
  and gives no rule. Refuse a data normalization together with a calculator input, or normalize the derived variable.
- **A cost the plan does not state.** `robust_asinh` divides by a median deviation from a median, so it does not see a
  frozen shift and scale before it. A `standard` data normalization followed by a fitted `robust_asinh` gave the same
  features as `robust_asinh` alone to `9e-16` (`equivariance.py`). With the default feature normalization, `standard`
  data normalization of a plain input does nothing. Tell the maintainer.

**6. The scheme configs sit in a layer that the config layer may not import. Verified.**

- **Evidence.** The plan registers `BatchNormalizationConfig`, `StandardConfig` and `RobustAsinhConfig` in
  `neurde/normalization/*.py` (L266-L318). The collision configs in `neurde/config` need `RobustAsinhConfig` as their
  default. `scripts/layering.py` puts `neurde.config` in layer 0 and `neurde.normalization` in layer 2, and
  `tests/contracts/test_layering.py` fails on an upward import. After `import neurde.config.run_models`, no module of
  `neurde.normalization` is loaded, so `NORMALIZATION_CONFIGS` would be empty and `{type: robust_asinh}` refused.
- **Change.** Do what collisions and filters do. The configs of the schemes go in `neurde/config/`, the classes in
  `neurde/normalization/`. Three small configs fit in `config/common/normalization.py`, with no new config file.
- **Related, by reading.** `build_normalization` indexes the registry directly (L210), so an unregistered name is a bare
  `KeyError`. `filter_class` calls `ensure_package_plugins` and `unknown_tag_message`. Copy that.

**7. `Normalize.needs_fit` would never run for a learned component. Verified.**

- **Evidence.** `LearnedComponent.needs_fit` returns `False` (`learned.py:60-68`). In the method resolution order of the
  plan's `LearnedEntropicBGK`, `LearnedComponent` precedes `Normalize` (`structure.py`). The pre-pass would then fit
  nothing, and every model would train unfitted. The plan does not say to delete the property.
- **Change.** Delete `LearnedComponent.needs_fit` in the same step, and name it in the plan.

**8. The pre-pass cannot be written as described. Verified by reading, and by a prototype of the loop.**

- **`observe` calls what `Normalize` does not have.** It needs `build_features` and `measuring`, which belong to
  `BaseCollision`. Only the elided body (L448-L451) hides this.
- **`core.fit_batches` is not defined** (L486). Each scheme has its own `fit_batches`. Today the front end's value holds
  for the chart too.
- **A dataset without a teacher scale is read twice.** `needs_fit` stays true, so the second stage reads up to
  `fit_batches` more batches, fits nothing, and logs `Fitted X: ` with an empty report. The prototype read 32 batches and
  not 16. Each pass also draws from the global random generator, so later random numbers differ from `main`. Today's
  message "no teacher scale in the data: chart scale left at 1" is lost, and so is the warning for an empty loader.
- **A solver is never fitted.** `fit_learned_models` returns early for a `BaseSolver`, and the plan keeps that part as it
  is (L481). An unfitted data scheme raises (L469). So `data_normalization: {type: standard}` on a run always raises.
- **What is safe.** `Reservoir` pads every batch to one size, so `all_gather` works when each rank reads the same number
  of batches, as today. The loader can be iterated twice, because `loader_skipping_done_batches` runs after the fit.
- **Change.** Give the model one hook that yields pairs of a scheme and the tensor it is fitted to. The base then
  observes, fits and reports. A second pass runs only if a scheme was held back by an unfitted data scheme. Log each
  scheme that found nothing. Refuse `standard` on a solver.

**9. The rule for an unfitted scheme is right, but the slots accept schemes that cannot work there. Verified by reading.**

- `front_end.is_fitted`, `active` and `config.transform` are read only in `front_end.py` and `learned_scale.py`. Moving
  the pass-through to `normalize_features` keeps the numbers, and `is_fitted` stays a Python flag for the compiler.
- `batch` is an `InvertibleNormalization`, so `build_normalization` accepts it for the output. `denormalize_output` then
  reads `self.applied`, which is `None`, and raises `TypeError` (`proto.py`). So L128-L129, "the single statement of
  which slots it can fill", is false.
- `output_normalization: {type: robust_asinh}` without `center: 0.0` fits a median, so a network output of zero is no
  longer BGK. `output_normalization: null` on an MLP makes `denormalize_output` call a method of `None`. A value on `deq`
  is built, fitted and ignored. Finding 13 removes all of these cases.

**10. Deleting `LearnedScaleCollision` breaks the check of which collisions train alone. Verified.**

- **Evidence.** `run_models.py:415, 419` asks `isinstance(collision, LearnedScaleCollision)` for `train_collision` and
  `eval_collision`. The plan does not mention the file. If `LearnedCollisionConfig` takes its place, `tau_net` and
  `corbetta` pass the check (`train_gate.py`), and neither can train alone.
- **Change.** Test for `LearnedEntropicBGKCollision | LearnedKBCCollision`, and add a test that `tau_net` is refused.
- **Related.** Under L566-L569, `Corbetta` gains `input_dists`, `input_observables` and three normalization blocks that it
  never reads. The house rule is that a key a class does not read is refused. With non-null defaults, `tau_net` would also
  hold an output scheme that nothing fits.

**11. The check named for "bit for bit" does not cover what the plan changes. Verified.**

- **Evidence.** `main_compare.py` (L722) runs the numeric collisions and the entropic MLP with `main`'s weights. A search
  of it finds no DEQ, CNN, U-Net, `tau_net`, `corbetta` or KBC MLP, no fitted front end or chart, and no backward pass.
  An unfitted model skips the code that moves.
- **Change.** Before step 1, store a baseline of `5cbe891` for all 12 learned methods, fitted and unfitted, in float32
  and float64, with gradients and under mixed precision. The other plan has a wider baseline (its section "The gate");
  say whether it is reused.

**12. The tag cannot tell two sets of statistics apart. Verified by reading.**

- **Evidence.** The tag holds the `type` (L666-L668). A collision trained alone with `standard` has its own mean. Inside
  a solver with `standard`, it finds the tag equal, does nothing, and reads inputs with the solver's mean. Its network
  then computes another function, with no error. This is the case that answer 3 describes.
- **The tag is also set for a partition, not a variable.** Something written later into a tagged partition counts as
  normalized.
- **An error leaves the carrier half changed.** `DataNormalizationMismatchError` can be raised at the second partition,
  after the first was normalized. Callers open their `try` after `normalize` returns (`base_collision.py:333-337`).
- **Change.** Compare the statistics, not the type, or give the collision the scheme object of the solver when both are to
  share one. Check every tag before the first change.

### Over-engineering

**13. The output slot is scope creep. Verified by reading.**

- **Evidence.** It adds two builders, `denormalize_output`, `normalize_output`, `output_target` and a config block to the
  base of every solver, equilibrium and surrogate. Two collision types use it, and one configuration of it is valid
  (`robust_asinh`, `center: 0.0`). The maintainer named three normalizations.
- **The smallest alternative.** The learned entropic and KBC types build one `RobustAsinh` with a fixed centre as a
  child module. `needs_fit`, `fit` and `arm_network` find every scheme with `self.modules()`. The hook of finding 8
  yields the pair of that scheme and the teacher's departure. The duplicated fit code still goes, and `Normalize` keeps
  its three normalizations. No config key is added.

**14. `alpha_of`, `gamma_of` and the two `output_target` bodies are the same code twice. Verified by reading.**

- They differ in the names of three config fields. Both read `entropic_scale` from the target. The three bounds are also
  written out again in `warm_start_state`, and the interval validator (`base_collision.py:115-124` of the config) needs
  two copies once `SCALE_FIELDS` is gone. The plan does not mention the validator.
- **Change.** Keep one property that returns the three bounds on each type's config, one validator function, and one
  function that takes the bounds. The width formula also appears twice, in `bound_scale` and `unbound_scale`. Keep the two
  functions in one file, so that the pair shares it.

**15. `LearnedCollision` is acceptable as a constructor and vague as more than that. Partly verified.**

- The method resolution order is valid (`structure.py`), and sharing the constructor is justified. The class also holds
  `run_per_cell`, which only the two MLPs use, and builds slots that `Corbetta` and `tau_net` do not have.
- The name is one word from `LearnedCollisionBase`, a public class that means "a network computes the collision whole"
  (`public.py:187`). Rename one of them.
- Keeping `LearnedEntropicBGK` and `LearnedKBC` is reasonable while they hold the output scheme and its target.

### Vagueness

**16. The per-variable schemes "made when first seen" lose what the pre-hook does today. Verified.**

- **Loading.** A state dict loaded before any forward is refused with `Unexpected key(s)` (`structure.py`). Today
  `_register_running_buffers` prevents that, and also refuses a checkpoint with another channel policy. The plan renames
  its error (L702) and does not say where the check goes.
- **Several ranks.** `RUNNING_STAT_PREFIXES` matches names that start with `_bn_running_` (`ddp.py:39-58`). The new name
  `running_mean` does not match, so the broadcast would stop without an error. `ddp.py` is not in the file list.
- **Keys.** A `/` is accepted in a `ModuleDict` key. A `.` is refused, and so is the name of a method such as `keys`.
- **Change.** For a collision, build the schemes in the constructor from `input_spec`, which knows the names and the
  channel counts. No first sight and no pre-hook are then needed. For the solver, keep today's lazy buffers.

**17. `denormalize` of `batch` undoes "the most recent normalize". Verified by reading.** Two calls to `normalize` before
one restore lose the first statistics. Today's `_feature_stats` has the same limit. In the feature slot, `applied` is
never cleared and keeps the graph of the last batch alive. Restoring the kept tensors (finding 5) removes the need.

**18. "One `arm_network` for every learned model" is not right. Verified by reading.** `LearnedEquilibrium` moves only its
method and keeps its renormalization in the dtype of the physics (`equilibrium.py:200-211`). The buffers of the
renormalization are one level down, and the shared body restores only buffers that the model holds itself. So
`LearnedEquilibrium` must keep its override. `Corbetta` has no autocast, so nothing reaches it.

**19. Feature normalization of other models is not addressed. Verified by reading.** The equilibrium closures build
features with the same `InputSpec`, and the plan gives their configs no slot. The surrogates hold their own centres and
scales (`surrogate/network.py:168-178`). So "`Normalize` holds every normalization of a model" (L26) is false. Say that
both are out of scope, or plan them.

**20. The two plans conflict. Verified by reading.** The other plan deletes `LearnedEntropicBGK` and `LearnedKBC`, makes
`LearnedScale` public and has every learned method inherit it, moves `build_features` and the filter to the base, and is
written against the rejected plan. This plan deletes `LearnedScale` and edits the same call sites. L591-L593 mentions only
the first point. State which plan runs first and what the second must rewrite.

### False or incomplete statements

**21. "After each step the tests are green" (L720) is false. Verified by reading.** Step 3 renames `front_end:`, and the
configs forbid unknown keys. `models/entropic_paper_entropy_root_deq.yaml` is updated in step 6, and
`tests/config/test_models.py` covers every model file. The public API snapshot, also in step 6, changes from step 2 on,
because `Fields.build` and `Fields.tagged` take `normalization_type`. Move the YAML, snapshot and docs into the step that
changes them.

**22. The file list and the rename table are far from complete. Verified.** 87 tracked files outside `docs/notes` hold a
name that the plan removes: 42 in `neurde`, 32 in `tests`, 11 in `docs`, one each in `configs` and `models`. Missing from
the plan, with a decision in each:

| File                                                        | What the plan must decide                                                     |
| ----------------------------------------------------------- | ----------------------------------------------------------------------------- |
| `config/run_models.py:90, 415`                              | The type of the run key, and finding 10                                       |
| `fields/carrier.py`                                         | The keyword of `Fields.build`, `ephemeral` and `tagged`, which is public      |
| `checkpoints/simulation.py`, `simulation/lifecycle.py`      | What `units_signature` stores when the setting is a block                     |
| `solver/base/solver.py:1231, 1309`                          | Both skip the conversion to case units under `"batch"`; what of `"standard"`? |
| `solver/lbm/forcing/build.py:284`                           | It refuses `"batch"` only, so `"standard"` would pass                         |
| `solver/surrogate/solver.py`, `solver/base/solver.py`       | The `channel_dependent` argument                                              |
| `runtime/distributed/ddp.py`                                | Finding 16                                                                    |
| `config/collisions/common/base_collision.py`                | `INTERFACE_EXEMPT`, below                                                     |
| `docs/_quartodoc.yml`, `docs/api/*.qmd` and five other docs | Only `docs/utils/normalization.qmd` is named                                  |

- **`INTERFACE_EXEMPT` is never mentioned.** It lists `front_end.fit_batches` and `front_end.cells_per_batch`. Without new
  paths, a checkpoint is refused when only the size of the pre-pass differs, and `tests/checkpoints/test_interface.py`
  fails.
- **`deq`** needs `output_normalization: null` (L647), and `configs/collision/entropic/learned/deq.yaml` is not in the list.

**23. Smaller corrections. Verified.**

- L97: the constructor is not "the same 15 lines, three times". `LearnedCollisionBase` has the checkpoint and precision
  lines only, with no front end and no move to the device.
- The counts of 10 and 11 call sites, the two callers of `ScaleChart.state`, commit `203cba2`, "no tracked YAML sets
  `normalization:`" and "the tag is never read to decide anything" are right.

### Missing tests

**24.** The plan names one test, the inverse of `bound_scale`. It also needs these:

- Bitwise equality of the split chart with stored values of today's chart, forward and backward.
- A float `fluid_mask`, a filter, a KBC split and a forced step, each with a data normalization on. The populations must
  be bitwise unchanged afterwards.
- A learned collision trained alone and then placed in a solver, with equal features in both.
- A state dict loaded into a fresh model, for each scheme, and the broadcast of running statistics by name.
- A pre-pass without a teacher scale, which must read the loader once and say so.
- A scheme from a plugin, a scheme without `denormalize` in the data slot, and an unknown name.

## Measurements

**The split of the chart** (`chart_split.py`). Today's `ScaleChart` against the plan's code, over 120 settings: two
physics dtypes, two network dtypes, five intervals (among them `[1, 3]` and `[1.9, 2.1]`) and six scales from `1e-40` to 1. Each
has 1,000,023 values of `y`, including both zeros, subnormal numbers, values around ±30, infinities and `nan`.

| Compared bitwise                                 | Settings with a difference | Values that differ |
| ------------------------------------------------ | -------------------------- | ------------------ |
| Forward                                          | 0 of 120                   | 0                  |
| Gradient with respect to `y`                     | 0 of 120                   | 0                  |
| Inverse, `state` against `unbound_scale`         | 0 of 120                   | 0                  |
| Fit, `ScaleChart.fit` against `RobustAsinh` at 0 | 0 of 2 dtypes              | 0                  |

**The dtype of the widths** (`chart_where.py`). `torch.where` with two Python floats returns float32 in a float64 run,
in both forms. The scale can then leave its interval, against the docstring of the module. The plan keeps this defect, and fixing
it changes numbers. Report it to the maintainer.

| Interval     | float64: above the upper end | float64: below the lower end |
| ------------ | ---------------------------- | ---------------------------- |
| `[1, 3]`     | 0                            | 0                            |
| `[1.9, 2.1]` | `1.5e-9`                     | `1.5e-9`                     |
| `[1.2, 2.7]` | stays inside                 | `1.2e-8`                     |

**A collision under today's `batch` method** (`data_norm.py`), one 4 x 4 carrier in float64:

| Collision                  | Scale without    | Scale with                 | Mean of `F_collided` without | with      |
| -------------------------- | ---------------- | -------------------------- | ---------------------------- | --------- |
| `bgk`                      | none             | none                       | 0.1123                       | 0.00064   |
| `entropic/newton`          | 2.0              | 1.1 to 1.8                 | 0.1123                       | `-1e-17`  |
| `entropic/piecewise`       | 1.905            | 1.481 to 1.905             | 0.1121                       | 0.00089   |
| `KBC/closed_form`          | 1.100 to 1.800   | `-2.0e304` to `-4.4e303`   | 0.1111                       | `-1.4e301` |

**Restoring `F` by arithmetic** (`data_norm.py`), one mean and deviation for the variable, 128 x 128 cells:

| dtype   | Size of `F - Feq` | Relative error of `F - Feq` | Values of `F` that change |
| ------- | ----------------- | --------------------------- | ------------------------- |
| float32 | `1e-4`            | `1.3e-4`                    | 33%                       |
| float32 | `1e-5`            | `1.3e-3`                    | 33%                       |
| float32 | `1e-6`            | `1.3e-2`                    | 33%                       |
| float64 | `1e-6`            | `2.4e-11`                   | 33%                       |

**The bracket under `torch.compile`** (`compile_bracket.py`). A BGK call that opens today's bracket was traced as one graph,
with and without `batch`, in training and evaluation mode, with a result equal to the eager one. The backend only traces
(no code generation) and the carrier was built inside the function. So the author's doubt (L803-L805) is mostly settled.
Every equilibrium already opens its bracket inside the step (`base_equilibrium.py:710`), and commit `e725d22` added the
early return so that a run converts nothing; its message does not mention the compiler.

**Tests run.** `test_front_end.py`, `test_learned_scale.py` and `test_layering.py` pass on the unchanged tree (29 tests).

## The maintainer's requirements, one by one

| Requirement                                                            | Status     | Reason                                                                                                                |
| ---------------------------------------------------------------------- | ---------- | --------------------------------------------------------------------------------------------------------------------- |
| "Feature" becomes data normalization, with a denormalization           | Partly met | Named and planned, but the restore is wrong for written variables (finding 3)                                         |
| The normalization class contains the feature normalization and its fit | Partly met | The slot is there. `observe` is not written, and closures have no slot (findings 8, 19)                               |
| Feature normalization has no denormalization                           | Met        | `normalize_features` has no inverse                                                                                   |
| Schemes are registered classes                                         | Partly met | The registry is right, the place of the configs is not (finding 6)                                                    |
| A scheme without a denormalization is for features only                | Met        | `build_normalization` refuses it. The reverse claim is false for `batch` (finding 9)                                  |
| DEQ-specific code moves to the entropic DEQ                            | Met        | `unbound_scale` and `warm_start_state` go to `entropy_root_core.py`                                                   |
| Answer 1: split the chart, no `LearnedScale`                           | Met        | Both are gone. Watch that `LearnedCollision` does not become the next one (finding 15)                                |
| Answer 2: where the DEQ code goes                                      | Met        | As agreed                                                                                                             |
| Answer 3: a collision normalizes its own data, never twice             | Not met    | Findings 1 to 5 and 12                                                                                                |
| Answer 4: update the configuration files                               | Partly met | Two YAML files are named, at the wrong step, and `deq` is missing (findings 21, 22)                                   |
| Answer 5: build `standard` now                                         | Partly met | It is specified, but it cannot be used on a solver and does nothing before `robust_asinh` (findings 5, 8)              |
| Answer 6: remove the unused chart                                      | Met        | Through a null setting. With finding 13 the two models simply build none                                              |
| Least new code, one source of truth, no layers                         | Partly met | The constructor and the fit are merged. The output slot and the twin methods add code (findings 13, 14)               |
| Numbers bit for bit                                                    | Partly met | The chart split holds. The harness does not cover the change, and the pre-pass can shift random numbers (8, 11)       |

## What the plan gets right

- The chart is a bound composed with the inverse of `robust_asinh`, exactly as eqs. (1) to (3) say, bit for bit.
- An unfitted output scheme must compute with scale 1, so the pass-through belongs outside the scheme.
- The data tag is written and never read to decide anything.
- `LearnedScale` holds unrelated things, and the table at L499-L506 gives most of them a sensible home.
- `Variants` supports a registry with one tag, and `config.filter` is the right pattern to copy.

## Confidence

- **Sure:** findings 1 to 4, 6, 7, 10, 16, 21 and 22, the split of the chart on CPU, and the claims marked verified.
- **Sure of the defect, less sure of the remedy:** finding 5. I did not build the block in `build_features`. It departs
  from the maintainer's stated sequence, so he must decide.
- **Not tested:** the chart on a GPU or in a compiled graph with code generation, the pre-pass on several ranks, and any
  step of the plan inside the repository. The prototypes of the pre-pass and of the restore are my reading of elided
  pseudocode, and the author may have meant something else.
- **Mine, not from a source:** the third option of finding 5, the hook of finding 8 and the alternative of finding 13.

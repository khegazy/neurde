---
kind: research
area: models
status: measured
opened: 2026-12-25
---

# Second review of the plan "Unit, data and feature normalization in `Normalize`"

This note reviews the fourth revision of [normalization_schemes.md](../plans/normalization_schemes.md) (1157 lines)
against `main` at `616bad8`. The first review, of the second revision, is
[normalization_schemes_plan_review.md](normalization_schemes_plan_review.md).

- Plan lines are written `L123`. Code paths are relative to the repository root, and `collisions/` stands for
  `neurde/solver/lbm/collisions/`.
- **Verified** means that a command was run or that the cited lines were read. **Suspected** means an argument without a
  run.
- **Blocker** means that the build cannot follow the text, or that following it changes numbers without an error.
  **Major** means that a contract test, a decision or a promise of the plan is broken. **Minor** is the rest.
- All scripts and their logs are in `/pscratch/sd/k/khegazy/neurde/gate/normalization_schemes_review_2/`, and the scripts
  are named there. Every run was on CPU with torch 2.15.0. No tracked source file was changed.
- The maintainer's decisions are taken as fixed. Where a decision has a cost, the cost is stated, and the proposed change
  stays inside the decision.

Terms: a _scheme_ is one normalization method as a class. The _pre-pass_ is the pass over a few train batches that fits
frozen statistics. The _chart_ is `ScaleChart`, which maps the number a network writes to the bounded scale of the
collision. The _teacher scale_ is the scale recorded in the training data. A _DEQ_ (deep-equilibrium model) is a model
whose output is the fixed point of a network map, and its _warm start_ begins from the scale of the previous step.

## Verdict

The one-object design is sound: a prototype gives the numbers of `main` in every bit, for all 12 learned methods,
fitted and unfitted, in 72 of 72 runs. The plan is **not fit to build from as written**, because its text of the fit and
of the unfitted object does not hold together: read literally, it refits frozen statistics, can change the warm start of
two DEQ models, and cannot fit `standard` or run the pre-pass of `deq`. The repairs are small changes to text and
pseudocode, none reverses a decision, and one of them (finding 4) needs an answer from the maintainer.

## Findings

### Blockers

**1. The fit overwrites statistics that are already fitted and should be frozen.** Blocker, verified.

- _Plan:_ L251-252 (`needs_fit` is true when "the input or the output is not fitted"), L254-259 (`observe` keeps "of x,
  and of the output target when given"; `fit` fits "each reservoir"), L530-533.
- _Code:_ `collisions/common/learned_scale.py:311-316` skips a front end or a chart that is already fitted, and `:318-323`
  states that rule. `tests/training/test_fitting.py:132` tests it.
- _What is wrong:_ The plan never says that a fitted side is left out. A pretrained model whose output has no fit yet has
  `needs_fit` true, so its feature statistics are fitted again on the new data. The weights were trained on the old
  statistics, and no error is raised. This happens each time such a model starts on a dataset with no teacher scale.
- _Evidence:_ `one_object.py` sets a fitted centre and scale of 0.25 and 7.0 and runs the sketched `observe` and `fit`.
  They become -0.056 and 0.715 (random data without a seed, so the new values vary between runs). With the rule of
  today they stay 0.25 and 7.0. `prepass.py` shows that `needs_fit` does stay true on `main` after a pre-pass without a
  teacher scale, and that the second start then leaves the features alone.
- _Smallest change:_ State in `observe` that it skips a side whose flag is set, and name the test at
  `test_fitting.py:132` in "Tests". `fit_inputs` can also skip building features that are not needed, as today.

**2. The unfitted output has two readings, and one changes the numbers of two DEQ models.** Blocker, verified.

- _Plan:_ L443-447 says that "`normalize` returns the features unchanged until they are fitted". L431-433 shows no such
  test. L842 calls `normalize(delta, output=True)` for the warm start. L1056-1057 promises unchanged numbers for an
  unfitted model.
- _Code:_ `ScaleChart.state` (`collisions/common/learned_scale.py:156-173`) always applies its formula, fitted or not.
  The callers are `entropy_root_deq.py:378` and `native_deq.py:321` in `collisions/entropic/learned/`.
- _What is wrong:_ The plan does not say what `normalize(output=True)` does before the output is fitted. If it passes
  through, like the features, the warm start is no longer the inverse of what `denormalize` does.
- _Evidence:_ `one_object.py`, for previous scales of 1.2, 1.9, 2.0, 2.3 and 2.9. Today the states are -0.9494, -0.1002,
  0, 0.3048 and 1.1793. With the pass-through they are -1.0986, -0.1003, 0, 0.3095 and 1.4722, and the scales come back
  as 1.1299, 1.8998, 2, 2.3045 and 2.9683. With the formula always applied, all values equal those of today.
- _Smallest change:_ Write the test in the pseudocode: `if not output and not self.is_fitted: return x`. Say that the
  output side always applies its formula, and add a test of the warm start of an unfitted model.

**3. The interface of the fit does not fit its own users.** Blocker, verified on a prototype of the pseudocode.

- _Plan:_ L261 declares `fit_statistics(cells, output_cells)`, and L402 and L472 write `fit_statistics(cells)`. L246
  declares `normalize(x, *, output=False)`, and L380, L407 and L473 write `normalize(x)`. L692 returns the teacher scale
  for every entropic method, and L723-726 says that `deq` holds no output statistics.
- _What is wrong:_
  - `standard` and the plugin example cannot be fitted.
  - `deq` and `paper_entropy_root_deq` inherit `output_target` from `LearnedEntropicBGK`. Their pre-pass hands an output
    to an object that has no buffer for it.
- _Evidence:_ `literal.py`. The fit of `standard` raises `TypeError: Standardization.fit_statistics() takes 2 positional
arguments but 3 were given`. The pre-pass of `deq` on data with a teacher scale raises `AttributeError: 'Robust'
object has no attribute 'output_scale'`. The pre-pass of the MLP passes. The bodies that the plan leaves as `...` are
  my reading of their comments.
- _Smallest change:_ Let `fit_inputs` ask for `output_target` only when `self.output_channels is not None`. Use one
  signature everywhere: either every scheme takes both arguments, or the base class calls `fit_statistics` once for each
  side. The second is shorter for a user who writes a scheme.

### Major

**4. The refusal rule leaves `standard`, `batch`, `none` and plugin schemes with almost no user.** Major, verified by
reading. It needs an answer from the maintainer.

- _Plan:_ L278-279 and L702-708 refuse every scheme but `robust_asinh` on a model with `output_channels`. L559-561
  refuses a fitted scheme as the data normalization of a solver. L95-97 quotes the maintainer: the feature normalization
  "can call any normalization function just for the features". L75 decides that `standard` is built.
- _What is wrong:_ Eight of the 11 methods with a feature normalization set `output_channels` (L1041), so they accept one
  shipped scheme only. The other three are `deq`, `paper_entropy_root_deq` and `tau_net`. The tau net is never fitted
  (L1088-1089), and the shipped configuration of the paper DEQ turns its transform off
  (`models/entropic_paper_entropy_root_deq.yaml:14-15`). So `standard` has one method, `deq`, on which it is likely to be
  used.
- _What is lost against `main`:_ L704-708 says that only the paper DEQ turns the transform off. The capability is general
  today. `prepass.py` runs the pre-pass of the entropic MLP with `front_end.transform=none`, and its chart is fitted to
  0.00102. The checkpoint test at `tests/checkpoints/test_interface.py:150-167` builds that kind of model, and the plan
  would refuse it. The comparison "features as they are, output fitted" can then no longer be run.
- _Smallest change:_ Keep one object, and let the base class hold the output statistics for any fitted scheme. `standard`
  would hold an `output_std`, and its `denormalize` would be linear. The alternative is to keep the rule. The plan should
  then tell the maintainer in one sentence that `standard` works on `deq` and `paper_entropy_root_deq` only.

**5. `null` and `none` contradict each other, and the refusals have no mechanism.** Major, verified.

- _Plan:_ L351 allows "a block or `null`". L514 and L619 build nothing for `null`. L448-450 says that a model "always has
  an object to call". L366 uses `{type: none}`, but L298-321 defines no config for it and L931 lists "the three scheme
  configs".
- _What is wrong:_
  - `feature_normalization: null` builds, and then fails in the first forward. `literal.py`: `AttributeError: 'NoneType'
object has no attribute 'normalize'`.
  - `{type: none}` would be refused as an unknown name, because the registry of configs does not hold it.
  - L515 passes `invertible=True` for a model with an output. `batch` and `standard` are invertible, so
    `normalization_class` accepts them. Nothing in the pseudocode refuses them, and the compose check of L348-349 cannot
    find the error before a job starts. For `none`, the message of L342 would say that it "can be a feature normalization
    only", about a feature normalization.
- _Smallest change:_ Give `none` a config class, and do not allow `null` on a method that calls `self.feature_norm`. Put
  the refusal in one place: a class attribute such as `fits_output: ClassVar[bool] = False`, read by
  `normalization_class`. Add `neurde/runtime/run_checks.py` (the filter check is at `:197-219`) to the file list.

**6. `ddp.py` may not import from `batch.py`.** Major, verified.

- _Plan:_ L557-558 and L942.
- _Code:_ `neurde/runtime/distributed/ddp.py:39` defines the prefixes. `scripts/layering.py` puts
  `neurde.runtime.distributed` one layer below `neurde.normalization`.
- _Evidence:_ `layering_check.sh`, on a copy of `main`. Unchanged, the scan exits with 0. With the import it prints
  `upward import: neurde/runtime/distributed/ddp.py -> neurde.normalization.batch` and exits with 1. The contract test
  `tests/contracts/test_layering.py` fails on an upward import (`scripts/layering.py:12`).
- _Smallest change:_ Keep the constant in `ddp.py` and import it in `batch.py`. Also write the new buffer names in the
  plan. _Suspected:_ the match reads only the last part of a name (`ddp.py:57`), so the short name `running_mean` would
  also match the buffers of PyTorch's own `BatchNorm` layers (`neurde/solver/surrogate/models/cno.py:127`,
  `neurde/utils/ml/unet.py:42-44`).

**7. Steps 3 and 4 cannot be separated as described.** Major, verified by reading.

- _Plan:_ L977-978 promises green tests and equal numbers after each step. Step 3 (L992-995) moves the fit to the hook,
  deletes `LearnedComponent.needs_fit` and introduces `LearnedCollision` and `run_per_cell`. Step 4 (L996-998) removes the
  chart and `LearnedScale` and adds `output_channels` and `output_target`.
- _Code:_ `ScaleChart` is fitted only by `LearnedScale.observe` and `fit`
  (`collisions/common/learned_scale.py:314-316, 330-331`), and it is applied inside `per_cell_scale` (`:269-298`), which
  step 3 replaces.
- _What is wrong:_ Between the two steps the plan names nothing that fits the chart, so a fitted model would change its
  numbers. Step 1 has a smaller form of the same problem: L296 "replaces" `FrontEndConfig` and `NormalizationType` while
  the code still uses them until steps 2 and 3.
- _Smallest change:_ Merge steps 3 and 4. Say in step 1 that the old config classes stay until the step that removes
  their last user.

**8. "Not normalized twice" is not implemented.** Major, verified.

- _Plan:_ L70-72 decides it. L895-896 says that `Normalize.normalize` "reads the tags of the carrier for the units and for
  the data". L502-504 describes the body as "as today", with the tag written. L187 says that the data tag is never read.
- _Code:_ `neurde/normalization/normalize.py:395-398` applies the method and writes the tag without reading it.
- _Evidence:_ `extra.py` calls `normalize` twice on `main` with the batch method. The second call applies the
  normalization again although the tag says `batch`. After the two matching `denormalize` calls the largest error is 6.5
  on values between 5 and 7.
- _Smallest change:_ Write the check in the pseudocode of L502-504: skip a partition whose tag already names a data
  normalization, and do not record it in `applied`. Add a test with two nested brackets. No collision is affected today.

**9. A `batch` scheme made at the first call starts in training mode.** Major, verified on a prototype.

- _Plan:_ L381-385 reads `self.training` of the scheme. L554 creates it at the first call.
- _Code:_ Today `feature_transform` reads `self.training` of the model (`neurde/normalization/normalize.py:480, 488`).
- _What is wrong:_ A new PyTorch module is in training mode. When a model in evaluation mode creates it, the scheme
  records running statistics, which today's code does not do. The next `model.eval()` then applies them.
- _Evidence:_ `literal.py`. After that `eval()`, the second state normalizes to a mean of 9.71 instead of 0. When the
  scheme is given the mode of the model, no statistics are recorded and the mean is 0.
- _Smallest change:_ Create the scheme with `.train(self.training)`, and test a first call in evaluation mode.

**10. `standard` has no guard for a constant or a non-finite channel.** Major, verified.

- _Plan:_ L402-408. `nanstd` (L404) exists neither in PyTorch nor in the repository, and `mean_like` and `std_like` are
  not defined.
- _Code:_ `neurde/normalization/robust.py:140-149, 164-166` drops cells that are not finite and gives a constant channel
  the scale 1.
- _Evidence:_ `literal.py`, in float64, compared with `robust_asinh`:

  | Channel                                     | `standard` | `robust_asinh` |
  | ------------------------------------------- | ---------- | -------------- |
  | Constant 1 in the fit, then the value 1.001 | 4.5e12     | 0.0010         |
  | One infinite cell among 1000                | `nan`      | 1.16           |
  | No finite cell                              | `nan`      | 0.88           |

- _Smallest change:_ Use the rules of `robust.py`: ignore cells that are not finite, use the mean 0 when none is left, and
  use the standard deviation 1 for a constant channel. Say what an unfitted `standard` does.

### Minor

**11. The baseline of step 0 fails on the ViT unless it sets the seed.** Verified. The plan (L981-986) does not mention a
seed. `ViT` has dropout of 0.1 and creates its positional embedding from the global random state at the first forward
(`collisions/entropic/learned/vit.py:67, 70, 254-265`). `vit_control.py` compares `main` with itself: 1280 values differ
without a seed and 0 differ with one. State the seed, the thread count and the forward that creates the embedding.

**12. The cast, the denormalization and the bound are written 12 times.** Verified by reading. L762-765 counts 11 places,
which is the number today. The one call inside `per_cell_scale` becomes two, one in each MLP. `entropy_root_deq.py`
(`:383, 396, 400`) and `native_deq.py` (`:330, 345, 349`) would each repeat the lines three times. The chart does the cast
once today (`learned_scale.py:150-154`). `extra.py` measures a forgotten cast: the departure is wrong by 0.5 % in the
median for a float32 output (fitted scale 1e-5), with no error. Let `denormalize` cast to the dtype of its own buffers.
In each of the two DEQ files, write the two lines once as a local function. Each model still makes the calls itself, as
answers 12 to 14 decide.

**13. The two type bases hold the same two members word for word.** Verified by reading. L684-697 gives both
`output_channels = 1` and the same `output_target`, because both read `"entropic_scale"` (today one line,
`learned_scale.py:314`). The test at L1010-1012 exists "so that the two copies of the glue do not drift", which concedes
that one rule has two sources. The body can be written once in `LearnedCollision`, driven by one class attribute that
names the target variable. Decision 11 keeps code this specific out of `collisions/common`, so the maintainer should
choose. The cost of keeping it is about four duplicated lines and one test.

**14. `denormalize` does not undo `normalize` while the object is unfitted.** Verified. L236-237 and L274-276 say that it
does when there is no `output_channels`. By L443-447 one side passes through and the other applies `sinh`. `one_object.py`:
0.1, 1, 3, 10 and 50 come back as 0.1002, 1.175, 10.02, 1.1e4 and 5.3e12. No user meets this today, because a solver
refuses a fitted scheme. Without `output_channels`, `denormalize` should pass through until the fit.

**15. A tau net inside a solver starts to give a warning that cannot be followed.** Verified by reading, and the run on
`main` gives no warning (`prepass.py`). `LearnedComponent.needs_fit` returns `False` today
(`neurde/solver/base/learned.py:60-68`). Step 3 deletes it, and the tau net then has an unfitted `feature_norm`. The
warning at `neurde/training/fitting.py:68-77` tells the user to pretrain the collision alone, which
`neurde/config/run_models.py:424` refuses. L571 says that the warning "stays as it is". Either exempt collisions that
cannot train alone, or change the message. `fit_batches` and `cells_per_batch` would also be two settings of this
collision that nothing reads (L736).

**16. "The random numbers drawn after the pre-pass are those of `main`" is false for the paper DEQ.** Verified on `main`,
and by argument for the plan. L587-588. Today this model runs a pre-pass, because its chart counts as unfitted. With data
read from file, the pre-pass moves the global random state (`prepass.py`: moved `True`; with resident data `False`). After
the change it has nothing to fit and runs no pre-pass, so what follows in a run with the same seed can differ. The new
behaviour is better. State it as an accepted difference.

**17. `RobustAsinhConfig.center` has no user.** Verified by reading. L320 and L428 allow a fixed centre. That served a
second object for the output, which answer 13 removed, and L425 fixes the centre of the output at zero without it. Delete
the key and the branch.

**18. A planned test fails on an interval that the config accepts.** Verified. L1009 tests that the bound "stays inside
its interval for every finite input", and L1083-1087 says that it does not for `[1.9, 2.1]`. `interval.py`: it leaves that
interval by 1.5e-9 in float64 and by 2.4e-8 in float32, and `[0.5, 2.3]` by 1.2e-8 in float64. It stays inside `[1, 3]`.
Test with a tolerance, or with the shipped interval only.

**19. The list of files is incomplete.** Verified by reading. It lacks `neurde/runtime/run_checks.py` (the compose check of
L348), `neurde/api/config.py:22, 64` and `neurde/api/collisions.py:129, 168` (public names), and the callers of
`feature=False` at `neurde/solver/base/rollout.py:160` and `neurde/solver/base/kinetic_solver.py:516`. L128-130 also does
not say that `solver.py`, `kinetic_solver.py`, `rollout.py`, `kbc.py` and `neurde/checkpoints/component.py` changed between
`5cbe891` and `616bad8`. My search found 89 tracked files with a removed name and L948 says 84. The difference may come
only from the search pattern, so record the pattern.

**20. Small gaps in the pseudocode.** Verified by reading.

- The base class gives every scheme a `fitted` buffer and a reservoir (L242-243), including `batch` and `none`, which
  never fit.
- `getattr(config, "feature_normalization", None)` (L621) hides a misspelled or missing field.
- The keys of the `ModuleDict` at L497 must hold the partition as well as the name, and may not contain a dot.
- `output_channels` already names a list on a surrogate, which is also a `Normalize`
  (`neurde/solver/surrogate/network.py:167`).

**21. Tests that the plan should name.** They follow from the findings above and are not in L1003-1024:

- one side fitted and the other not (1), and the warm start of an unfitted model (2);
- the pre-pass of `deq` with a teacher scale (3);
- each refusal, with its message, and `null` (5);
- nested data brackets (8) and a first call in evaluation mode (9);
- constant and non-finite channels for `standard` (10);
- a network in float32 inside a float64 collision, with gradients (12);
- a tau net inside a solver (15);
- one compiled model, and the build of every YAML file in `models/`.

## Measurements

| What was run                                                                                          | Script              | Result                                                                                                                                                                                         |
| ----------------------------------------------------------------------------------------------------- | ------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| One-object `RobustAsinh` against `FeatureFrontEnd` and `ScaleChart`: 96 cases, 2,193,600 chart values | `one_object.py`     | 0 values differ in any bit: features, chart, both gradients, inverse and fit                                                                                                                   |
| All 12 learned methods, two steps each, outputs and parameter gradients                               | `models12.py`       | 72 of 72 runs with 0 differing values (66 distinct settings, because `deq`, `vit` and `corbetta` take no mixed precision). The 18 mixed-precision runs on CPU only cast the network to float32 |
| The ViT of `main` against itself                                                                      | `vit_control.py`    | 1280 values differ without a seed, 0 with one                                                                                                                                                  |
| The pre-pass of `main` with real trainers                                                             | `prepass.py`        | MLP: 12 feature scales, chart scale 0.00102, also with the transform off. Two starts without a teacher read 4 batches each                                                                     |
| The pseudocode taken literally                                                                        | `literal.py`        | Findings 3, 5, 9 and 10. `Corbetta` passes through the shared constructor with 0 channels                                                                                                      |
| State dict, cast and compile of the one object                                                        | `state.py`          | Flags are restored on load. One graph. 0 values differ from eager without code generation                                                                                                      |
| Compiled with code generation on CPU, `main` against the one object, float32 and float64              | `extra.py`          | 0 values differ between the two. Both differ from their eager runs, as compiled code does                                                                                                      |
| `normalize` twice under `batch`; a forgotten cast                                                     | `extra.py`          | Findings 8 and 12                                                                                                                                                                              |
| The pre-pass of `main` on a mixture of two simulations                                                | `extra.py`          | 16 of 36 batches read, 10 from one simulation and 6 from the other                                                                                                                             |
| The bound at the ends of three intervals                                                              | `interval.py`       | Finding 18                                                                                                                                                                                     |
| The layering scan on a copy of `main`                                                                 | `layering_check.sh` | Exit 0 unchanged, exit 1 with the import of L557                                                                                                                                               |

## Requirements

| Requirement                                                                    | Status    | Plan lines                 | Remark                                                                                       |
| ------------------------------------------------------------------------------ | --------- | -------------------------- | -------------------------------------------------------------------------------------------- |
| (a) "Feature" normalization renamed data normalization, with a denormalization | Satisfied | L33-34, L502-507, L956-968 | The check against a second application is missing (finding 8)                                |
| (b) Feature normalization is in `Normalize` and is fitted there                | Partly    | L511-537                   | It is built and fitted there. The fit is not specified correctly (findings 1 to 3)           |
| (c) Registered schemes, some for features only and others for both             | Partly    | L289-346, L457-480         | The registry covers both kinds. Most methods accept one shipped scheme only (finding 4)      |
| (d) DEQ-specific code moves to the entropic DEQ                                | Satisfied | L820-843                   | The inverse agrees with `main` in every bit, once finding 2 is settled                       |
| `LearnedScale`, `ScaleChart` and their file are deleted                        | Satisfied | L591-605, L996-998         | The order of the steps needs a change (finding 7)                                            |
| One object, `self.feature_norm`, called by each model                          | Satisfied | L113-121, L750-760         | Bit for bit. The repeated lines are finding 12                                               |
| `accepts_data_normalization` is `False` everywhere                             | Satisfied | L866-890                   | It changes no number, because no collision has a data normalization today                    |
| `standard` is built                                                            | Partly    | L393-409                   | It cannot be fitted (finding 3), has no guards (10) and few users (4)                        |
| The unused chart of two DEQ models is removed                                  | Partly    | L723-726                   | The inherited `output_target` breaks the pre-pass of both when they fit features (finding 3) |
| Code rules: one source, least new code                                         | Partly    | L684-697, L320, L762-765   | Findings 12, 13 and 17                                                                       |

## Stale or contradictory passages

- L36 "It has no inverse." and L46-48 "The arithmetic of the chart is the `denormalize` of the `robust_asinh` scheme".
- L43-45 "**Three schemes ship**" with "A fourth, `none`", and L931 "the three scheme configs", and L366 `{type: none}`.
- L457 "The "feature only" rule has no shipped example." and L448 "**A fourth scheme, `none`, returns its input.**" The
  message of L342 shows that `none` would count as feature-only.
- L351 "A config holds a block or `null`" and L449 "then always has an object to call".
- L261 `fit_statistics(self, cells, output_cells)`, and L402 and L472 `fit_statistics(self, cells)`.
- L431-433, where `normalize` has no pass-through, and L444 "`normalize` returns the features unchanged until they are
  fitted".
- L485 "It gains one config argument, the feature step and the fit." and L121 "There is no wrapper method on `Normalize`
  between the model and the object."
- L187 "It is written (`normalize.py:397, 418`) and never read." and L895 "which reads the tags of the carrier for the
  units and for the data".
- L725 "They hold no output statistics and wait for no fit of them." and L690-692, the `output_target` that they inherit.
- L813-814 "compared today's `ScaleChart` with the code above". The first review measured an earlier form with separate
  pieces, not the one-object code of this revision. `one_object.py` now measures the one-object form, and the claim holds.
- L1009 "stays inside its interval for every finite input" and L1085 "the scale then leaves the interval by `1.5e-9`".
- L1113 "Each type base holds one `RobustAsinh`, and the fit finds it in the module tree." and L620, where
  `LearnedCollision` builds it, and L532, where the fit reads `self.feature_norm`.
- L1115 "Open question 4." and L1120 "Open question 3", and L1028 "One question".
- L108-109 "so the free functions of answer 11 are not needed" and L663-676, which adds two free functions to `utils`. If
  the maintainer asked for them later, the list of answers should say so.
- L1026-1050 asks where the calls go. Answer 14 (L119-121) already says that a model calls them on `self.feature_norm`,
  which is the reading that the plan takes. Only the maintainer can close the question.

## Confidence

**Verified by a run, on CPU:** the equality of the one-object design with `main` for the 12 methods; the failures of the
literal text in findings 1 to 3, 5, 9 and 10; the import of finding 6; the behaviour of `main` in findings 8, 11 and 16;
the pre-pass of `main`; the compiled comparison of the tensor code. The one-object code and the literal code are my own
prototypes of the pseudocode. A different reading of a body that the plan leaves as `...` could behave differently, and
that ambiguity is the finding.

**Verified by reading only:** findings 4, 7, 13, 17, 19 and 20; the count of 12 in finding 12; the effect of the plan on
the tau net (finding 15).

**Suspected:** the match of a short buffer name with PyTorch's `BatchNorm` (finding 6); that a training run of the paper
DEQ differs after the change (finding 16), which follows from the measured shift of the random state.

**Not tested:** a GPU, and so real mixed precision, compiled code on a GPU and its speed; more than one rank, for the
broadcast of running statistics and for the gathering of cells; a compiled step of a whole model; a long training run; the
plan's order of work, because no step was built in the repository.

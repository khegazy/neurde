---
kind: plan
area: models
status: partial
opened: 2026-12-25
---

# Unit, data and feature normalization in `Normalize`, with registered schemes

**Status:** built on the branch `normalization_schemes`, from `616bad8` (2026-12-25). The
design is the fifth revision, with the maintainer's answers 1 to 24 ([Decided](#decided)).
Two adversarial reviews are answered: the
[first](../research/normalization_schemes_plan_review.md) in the third revision, and the
[second](../research/normalization_schemes_plan_review_2.md) in the fifth
([What the reviews changed](#what-the-reviews-changed)). Where the code differs from the
text below, [What the build changed](#what-the-build-changed) says so, and the code wins.
One reading and one placement await confirmation ([Open questions](#open-questions)).

**Replaces:** the draft `data_normalizations_in_normalize.md`, which was never committed
and whose central idea the maintainer rejected.

**Code level:** the code blocks are pseudocode that shows the organization. The
implementation is research-grade (kept and shared code).

**Line numbers** are those of commit `616bad8`, the head of `main` on 2026-12-25.

**Evidence.** The scripts of the two reviews' measurements are kept in
`/pscratch/sd/k/khegazy/neurde/gate/normalization_schemes_review/` and
`/pscratch/sd/k/khegazy/neurde/gate/normalization_schemes_review_2/`. Every run was on CPU.

## Summary

- **`Normalize` holds three normalizations, each with a clear name.**
  - _Unit normalization_ (exists, unchanged): case units to lattice units and back.
  - _Data normalization_ (today's misnamed "feature normalization"): acts on the input
    data in the carrier, and is undone.
  - _Feature normalization_ (today's `front_end.py`): acts on the feature tensor right
    before the network. On a model whose network writes a quantity that must be mapped
    back, the same object also denormalizes that output.
- **`Normalize` has one function for each type and operation** (answers 21 and 22):
  `unit_normalize`, `unit_denormalize`, `data_normalize`, `data_denormalize`,
  `feature_normalize` and `feature_denormalize`. `normalize_units_data` and
  `denormalize_units_data` call the unit and the data functions, and replace today's
  `normalize` and `denormalize`.
- **A normalization method is a registered class, a _scheme_.** `Normalize` holds no
  arithmetic of any method. A scheme with a `denormalize` can be a data or a feature
  normalization. A scheme without one can be a feature normalization only.
- **The fit lives in the normalization code.** The scheme base class holds the sampling
  of cells, the `fitted` flag and the fit. `Normalize` holds `needs_fit`,
  `feature_observe` and `feature_fit`. The pre-pass of the trainer hands them the
  tensors. `LearnedCollision` holds no function of the fit (answer 24).
- **Four schemes ship:** `batch` (the arithmetic of `feature.py`), `robust_asinh` (the
  arithmetic of `front_end.py`), `mean_center_std` (new: frozen mean and standard
  deviation) and `none` (returns its input). `{type: none}` is how a config switches a
  normalization off, so a model always has an object to call.
- **`LearnedScale`, `ScaleChart` and `learned_scale.py` are deleted.** The fitted half
  of the chart is the `denormalize` of the `robust_asinh` scheme, described as a way to
  retrieve a heavy-tailed quantity from the output of a network (decided, answers 11 to
  13). The bound is a function in `utils` (answer 15). Each model calls both after its
  network. The second review built a prototype of the one object and measured the
  numbers of `main` in every bit, for all 12 learned methods, on CPU.
- **There is no fourth slot for the output.** The second revision had one. The review
  called it scope creep, and it is gone.
- **No collision takes a data normalization today.** The class boolean
  `BaseCollision.accepts_data_normalization` is `False` on every collision, `Corbetta`
  included (decided, answers 9 and 10). It is there for fully learned collisions that do
  not exist yet. The first review measured that a data normalization corrupts every collision
  that runs physics, without raising an error.
- **Scope.** This plan covers the solvers' data normalization and the learned collisions.
  The learned equilibrium closures and the surrogates keep what they have
  ([Out of scope](#out-of-scope)).

## What the build changed

The build made these choices where the pseudocode below says something else. They are the
builder's, not the maintainer's.

1. **A scheme names its statistics in `STATISTICS`,** a mapping from the name of a
   statistic to its value before the fit. The base class makes the buffers of both sides,
   samples, fits, freezes and loads them, so that a scheme that is fitted writes
   `normalize`, `denormalize` and `fit_statistics` only. There is no class attribute
   `fits`: a scheme with statistics is fitted.
2. **A scheme does not know that a denormalization is switched off.** The argument
   `denormalizes` is gone. With `denormalize_output: false` the scheme is built without an
   output side, and `Normalize.feature_denormalize` returns what the network wrote in the
   dtype of the run. `feature_normalize(..., output=True)`, which the warm start of a DEQ
   calls, returns its argument in the same case.
3. **`build_feature_norm` takes a config and not `None`.** `LearnedCollision` calls it only
   if its config has a `feature_normalization`.
4. **The key `denormalize_output` alone says whether the output is denormalized**
   (answer 26). The constructor of `LearnedCollision` then gives the scheme one output
   channel, and the compose check of a run reads the same key.
5. **Each of the two latent DEQs has a local function `alpha_of`** for the denormalization
   and the bound, which its solve calls three times. The text below says that no helper is
   added. The review of the build showed three copies in one function.
6. **`batch` as a feature normalization takes no cell filter** (`couples_cells`). The review
   of the build showed that a batch in which no cell acts gave `nan` statistics.
7. **The public API** gained the configs in `neurde.api.config`, the scheme base classes and
   the registry in `neurde.api.core`, and `LearnedCollision`, `run_per_cell` and
   `bound_to_interval` in `neurde.api.collisions`, so that a plugin can write a scheme or a
   learned method.

**What the second review of the build changed.** An adversarial review ran the code after the
first commit. The maintainer decided item 1 and asked for the fixes. The builder chose how
each is made.

1. **`batch` features take their statistics over the fluid cells only.** The collision passes
   `cells=self.acting_cells(fields)` to `feature_normalize`. The other schemes ignore it.
2. **Mixed precision no longer rounds the fitted statistics** to float32. `arm_network` puts
   the buffers back after its cast.
3. **A resume under another scheme is refused.** Before, the checkpoint loaded and the new
   scheme counted as fitted.
4. **A carrier with the tag of another scheme is refused before its units change.**
5. **Two variables can no longer share a data scheme.** The key of a scheme escapes `_`, `/`
   and `.` in the name of the variable.
6. **The warm start of a DEQ with no last scale** starts from the initial scale, also when
   the output has statistics with a mean that is not zero.
7. **A `feature_normalization` on a class that is not a `LearnedCollision`** gives a
   `ValueError` and not a failed assertion.

**`output_target` moved to the pre-pass (answer 25).** The maintainer: "The collision classes
are just for collision functions, this is a normalization function and the normalizations
are independent of the collisions." `fit_learned_models` now computes the departure of the
recorded scale from its initial value, in one place.

**The class attribute `output_channels` is gone (answer 26).** It repeated what the key
`denormalize_output` says, and its number was always 1. The argument `output_channels` of a
scheme stays, because it sizes the statistics. These two changes replace answer 16, and the
text below that places the two members on the type bases.

**Left as it is, by the maintainer's decision:** `data_normalization: {type: batch}` on an LBM
solver. Its closures and its collision then compute on normalized values, as on `main`. The
run is not refused, and the documentation warns about it.

**Two defects left for later.** Both are also on `main`:

- Under a data normalization, the forecast, the recorded files and the loss stay in lattice
  units (`payload_for_file` and `merge_recording` in `neurde/solver/base/solver.py`).
- The pre-pass samples solid cells along with fluid cells.

**What was measured, against `main` at `616bad8`.** The CPU and the GPU runs were repeated
after the fixes of the second review. No value differs in any bit, except in the first item
after those fixes: 9 of its 96 settings differ, the same 9 on CPU and on GPU, all fitted, in
float64 and with mixed precision. Fix 2 is the only cause, because no setting differs
without it on either device.

- The outputs and the parameter gradients of the 12 learned methods, two steps each,
  unfitted and fitted, in float32 and float64, with and without mixed precision (96
  settings), on CPU and on one GPU. For the fitted `tau_net` the branch was given
  `feature_normalization: {type: robust_asinh}`, which is what `main` always built.
- The trained weights of `mlp`, `deq`, `native_deq` and `paper_entropy_root_deq` after a
  short `train_collision` run with its pre-pass, on CPU.
- One output of a compiled `mlp` and a compiled `cnn`, on CPU.

The scripts and the stored values are in
`/pscratch/sd/k/khegazy/neurde/gate/normalization_schemes_build/`.

## Decided

The maintainer's answers of 2026-12-25 to the six decisions of the first revision.

1. **The chart is split.** `LearnedScale` should not exist: "a baseclass that 'learns
   scales' is so vague and meaningless."
2. **The DEQ-only code** is the inverse of the chart and the warm start. It moves to the
   entropic DEQ files.
3. **A collision does its own data normalization,** because it can be trained apart from
   the solver. `Normalize` reads the state of the carrier, for the units and for the
   data, so that nothing is normalized twice.
4. **Old checkpoints are not kept.** The configuration files are updated.
5. **The scheme of frozen mean and standard deviation is built now.** It was first called
   `standard`, and is `mean_center_std` since answer 18. The two reviews use the old name.
6. **The chart that `deq` and `paper_entropy_root_deq` never call is removed.**

The maintainer's answers of 2026-12-25 to two questions of the third revision.

7. **This plan runs before `collision_forward_in_base.md` (an uncommitted draft).**
   That plan is a draft with no approved decision, and it is written against the plan
   that this note replaces. It makes `LearnedScale` public, has every learned method
   inherit it, and edits the same call sites. Before it is built it is rewritten in three
   places: its learned methods inherit the two type bases that this plan keeps (answer
   11), not `LearnedScale`; its `forward` calls
   `self.feature_normalize` where it calls the front end; and its `build_features` in the
   base no longer holds a data normalization (answer 9).
8. **Two names.** `LearnedCollision` is the class that holds the one constructor of the
   learned collisions. `FullyLearned` is today's public `LearnedCollisionBase`.

The maintainer's answer of 2026-12-25 to open question 1 of the third revision.

9. **A data normalization is for a collision that a network computes whole.** More such
   collisions will be written. `BaseCollision` gains the boolean
   `accepts_data_normalization`, which gates the calls of the data normalization and of
   its denormalization. A collision that computes physics does not accept one. What
   conditions the inputs of its network is the feature normalization, which "can call
   any normalization function just for the features".
10. **`Corbetta` does not accept one either.** It reads the run mask and the filter and
    computes a BGK collide inside its forward. The maintainer: "Do not overengineer here
    and make the code confusing for the sake of a single collision operator, make the
    accept data normalization boolean false instead, that's why it's there."
11. **The arithmetic of the chart is general code in `utils`.** There is no mixin for two
    collision types, and nothing this specific in `collisions/common`. The code is "moved
    to utils and described as a means of retrieving heavy tails from of neural network
    outputs". The plan author checked that reading against the code and a measurement
    ([the chart](#the-chart-and-the-code-of-the-entropic-deq)).
12. **`RobustAsinh` holds all of it, and each model calls it.** The class has the
    normalization, the denormalization and the fit, so the fitted half of the chart
    needs no free function (the bound is answer 15). A feature normalization may have a denormalization, "but it is not
    necessary". "Since the denormalization must happen within the model and not at the
    end of the collision function, both the feature normalization and denormalization
    should be moved to inside the model and called in each model."
13. **One object holds both.** A model holds one `RobustAsinh`, with the fit variables
    of the features and those of the output. "A second instance is not fine, these need
    to be in the same class. Having two instances of the class is effectively similar to
    separating the class and putting the denormalization in the utils." The rule behind
    it: "making two instances or splitting capabilities between different files and
    folders makes the code confusing."
14. **The member is `self.feature_norm`,** and a model calls
    `self.feature_norm.normalize(...)` and `self.feature_norm.denormalize(...)` on it.
    Answer 21 later added the functions `feature_normalize` and `feature_denormalize` on
    `Normalize`, and a collision method now calls those. The member keeps its name.
15. **The bound is a tool in `utils`.** The maintainer, in the message between answers
    12 and 13: "The bound_to_interval function should be a tool moved to utils." The
    bound has no statistics, so it is not part of a scheme.

The maintainer's answers of 2026-12-25 to two questions of the fifth revision.

16. **The two type bases keep their two copies.** `LearnedEntropicBGK` and `LearnedKBC`
    each hold `output_channels = 1` and the same `output_target`: "keep it as is".
    Answers 25 and 26 later removed both members from the two bases.
17. **The calls are in the collision method.** "The feature normalization and
    denormalization calls should happen inside the collision method, which is a
    realization of a collision type." For the entropic MLP that is
    `MLP.entropic_scale` (`entropic/learned/mlp.py`). It is not the collision type
    (`EntropicBGK.forward`) and not the network module (`DenseNet.forward`).

The maintainer's answers of 2026-12-25 to the remaining question of the fifth revision.

18. **The second fitted scheme is `mean_center_std`.** "The name standard is terrible and
    unclear, call it mean_center_std. The denormalization should undo this by descaling
    and adding the mean back." So `denormalize(z) = z * std + mean`, on the output side
    with the mean and the standard deviation of the output's target.
19. **"Only use the feature normalization if the current code uses it."** The plan reads
    this as: no method gains a call that it does not have today
    ([Open questions](#open-questions)).
20. **The denormalization of a feature normalization can be switched off.** "Allow for
    the ability to turn the denormalization off for feature normalization."

The maintainer's answers of 2026-12-25 on the functions of `Normalize`.

21. **One function for each type and operation.** "For types unit, data, and feature,
    they each have an operation normalization and denormalization. For each type and
    operation, the normalization class should have a function <type>\_<operation>(...)
    which can be an alias of calling the normalization scheme class." The six functions
    are `unit_normalize`, `unit_denormalize`, `data_normalize`, `data_denormalize`,
    `feature_normalize` and `feature_denormalize`. Writing the operation as a verb is
    the plan author's reading of `<operation>`.
22. **The two general functions are renamed.** "The unspecific normalize and
    denormalized should call the unit and data functions. It should be named
    normalize_units_data and the denormalization variant." So `normalize` becomes
    `normalize_units_data`, and `denormalize` becomes `denormalize_units_data`.
23. **A config has the key `data_normalization` only if its collision can use it.** "The
    config should not gain a data_normalization if it can't use it." No collision accepts
    a data normalization today (answers 9 and 10), so no collision config gains the key.
    The first collision that sets `accepts_data_normalization` adds it to its own config.
24. **`LearnedCollision` holds no function of the fit.** "In LearnedCollision, there are
    functions related to the fit of the feature normalization. These don't seem like
    they should live there." The maintainer did not say where they go. Where the plan
    puts them is the plan author's proposal ([Open questions](#open-questions)).
25. **The target of the output is computed in the pre-pass** (2026-12-26, after the build).
    "Move it to the fitting pass. [...] The collision classes are just for collision
    functions, this is a normalization function and the normalizations are independent of
    the collisions." It replaces the part of answer 16 about `output_target`.
26. **The collision classes have no `output_channels`** (2026-12-26). The maintainer asked
    whether the variable is needed. It is not, and the maintainer approved its removal. It
    replaces the rest of answer 16.

## The starting point

The build starts from `main` at `616bad8` (pull request 9, 2026-12-25), on a new branch.
That commit holds the whole `collisions_reorganization` branch, squash-merged, so every
class this plan names is on `main`. It also holds what was added after the commit that
the earlier revisions were written against (`5cbe891`). Of the files this plan touches,
`neurde/normalization/`, `learned_scale.py`, `fitting.py`, `ddp.py`, `carrier.py`, the
ten other learned methods and `models/*.yaml` are unchanged. What did change:

| What `main` added                                                                                                                                                | What it means here                                                                                                                                                                                 |
| ---------------------------------------------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `BaseCollision.gathers_acting`. The entropic MLP gathers only under a filter. The KBC MLP never gathers. Both set the features outside the acting cells to zero. | The line that zeroes the features stays before `self.feature_normalize`, so the numbers stay. `run_per_cell` is handed the whole grid by the KBC MLP.                                              |
| Ten lines in `base_collision.py` before `__init__`                                                                                                               | The line numbers of this note moved. They are updated.                                                                                                                                             |
| One set of weights trained on several simulations (`training/case_models.py`)                                                                                    | It shares learned closures only, and refuses a learned collision inside a solver. A collision that trains alone is built once, for the first simulation, so its fit is still one fit of one model. |
| A run names its `simulation`, not its `case`, and reads it from `data=[...]`                                                                                     | No name of this plan changes. The units of a simulation are still called the units of the case in `normalize.py`.                                                                                  |
| `InputSpec.pointwise`                                                                                                                                            | Nothing. This plan no longer adds a method to `InputSpec`.                                                                                                                                         |
| A few lines in `solver/base/solver.py`, `kinetic_solver.py`, `rollout.py`, `kbc/kbc.py` and `checkpoints/component.py`                                           | The renames of this plan touch these files. The line numbers of this note are those of `main`.                                                                                                     |

- **The baseline of step 0 is `main` at `616bad8`.** The two accepted differences from the
  older `main` (the relaxation written `F + (Feq - F) / tau`, and the solid cells) are in
  that commit, so step 0 compares against it with no exception.
- **Where this note lives.** It is an untracked file of the old worktree
  `neurde_collisions`, whose branch is merged and whose remote is deleted. The first
  commit of the build branch carries it, with the two review notes, into `docs/notes` of
  `main`. Two notes that it links to are also untracked files of that worktree and are
  not on `main`: `collision_forward_in_base.md` and `data_normalizations_in_normalize.md`.
  The maintainer says whether they go to `main` too.

## Terms

- **Carrier.** The `Fields` object that holds the partitions (`dists`, `observables`,
  `mesoscopic` and so on) of a state.
- **Stored variable.** A tensor that the carrier holds under a name, such as `F` or
  `density`.
- **Calculator.** A registered function that derives a variable from the carrier, such as
  the departure `Fneq = F - Feq`.
- **Features.** The tensor of shape `(batch, channels, *grid)` that `build_features`
  makes from stored variables and calculators, and that the network reads.
- **Scheme.** One normalization method as a class. It acts on one tensor of shape
  `(batch, channels, *grid)`.
- **Side.** A scheme that fits holds statistics for what it normalizes (the _input
  side_). On a model whose network writes another quantity, it also holds statistics
  for what it denormalizes (the _output side_).
- **Tag.** A note on the carrier that says what was applied to a partition. There is one
  for the units (`fields.units`) and one for the data normalization
  (`fields.normalization_type` today).
- **Bracket.** A `normalize_units_data` call, a body, and the matching
  `denormalize_units_data` call (today `normalize` and `denormalize`).
- **Pre-pass.** The pass over a few train batches, before the first training step, that
  fits the statistics of the schemes that need a fit (`neurde/training/fitting.py`).
- **Chart.** `ScaleChart`, the map from the number a network writes to the bounded scale
  of a learned collision (`alpha` of the entropic collision, `gamma` of KBC).
- **Teacher.** The numeric collision that produced the training data.
- **Type and method.** A collision type is a family that shares the relaxation
  (`entropic`, `KBC`). A method is one way to compute what the type needs
  (`entropic/cnn`).
- **DEQ (deep-equilibrium) collision.** A learned collision whose scale is the fixed
  point of a network map. There are four: `deq`, `entropy_root_deq`, `native_deq` and
  `paper_entropy_root_deq`. A **warm start** begins the iteration at the scale of the
  previous step.
- **Layer.** `scripts/layering.py` orders the packages. A package may import only from
  its own layer and the layers below. `neurde.config` is in the lowest layer.

## What exists today, and what is wrong with it

| What                                    | Where                                                           | Problem                                                                                                                |
| --------------------------------------- | --------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------- |
| Unit conversion                         | `Normalize.normalize` / `denormalize`                           | None.                                                                                                                  |
| "Feature" (batch) normalization         | `Normalize.feature_transform`, `feature.py`                     | It normalizes the data of the carrier, so the name is wrong. Its one method is hard-wired into `Normalize`.            |
| The data tag                            | `fields.normalization_type`                                     | It is written (`normalize.py:397, 418`) and never read. Only the units are checked before they are applied.            |
| Front end (`asinh` of robust features)  | `front_end.py`, built by two collision bases                    | It is the real feature normalization, and `Normalize` does not know it. Each collision calls it by hand, at 10 places. |
| Fit of the front end                    | `LearnedScale.observe`, `fit`, `needs_fit`                      | The fit orchestration sits in a collision base class, so no other model can use it.                                    |
| Chart, and its own fit                  | `ScaleChart` in `learned_scale.py`                              | It repeats the fit bookkeeping of the front end (a `fitted` buffer, a reservoir, `observe`, `fit`).                    |
| Inverse of the chart                    | `ScaleChart.state`                                              | Only two DEQ models call it (`entropy_root_deq.py:378`, `native_deq.py:321`).                                          |
| The constructor of a learned collision  | `LearnedScale`, `LearnedRelaxationRate`, `LearnedCollisionBase` | The checkpoint and precision lines are written three times, and the front end and the move to the device twice.        |
| Keeping statistics in the physics dtype | Two `arm_network` overrides                                     | Written twice (`learned_scale.py:343-356`, `learned_relaxation_rate.py:196-203`).                                      |

Four facts about the code shape the design.

1. **No collision has a data normalization today.** `BaseCollision` does not pass
   `normalization_type`, so it is always `"none"` (`base_collision.py:135`).
2. **A run skips the bracket of a collision.** The collide step passes
   `is_normalized=True` (`collide_step.py:192, 201`), and `BaseCollision.normalized`
   returns at once (`base_collision.py:340-342`).
3. **`Normalize.__init__` runs before a model knows its feature channels**
   (`base_collision.py:135-141`).
4. **`BaseCollision.build_features` is the one place where every learned collision reads
   its inputs,** and it runs inside the `measuring` bracket, which has already put the
   right equilibrium on the carrier (`base_collision.py:268-319, 530-547`).

## The design

### The three normalizations of `Normalize`

| Normalization | Acts on                                  | Normalized by                                                 | Denormalized by                                           | Scheme required                                                                 |
| ------------- | ---------------------------------------- | ------------------------------------------------------------- | --------------------------------------------------------- | ------------------------------------------------------------------------------- |
| Unit          | Each partition of the carrier, in place  | `unit_normalize`, first in `normalize_units_data`             | `unit_denormalize`, last in `denormalize_units_data`      | None. It is not a scheme.                                                       |
| Data          | Variables of the carrier                 | `data_normalize`, second in `normalize_units_data`            | `data_denormalize`, first in `denormalize_units_data`     | One that has `denormalize`                                                      |
| Feature       | What a network reads, and what it writes | `feature_normalize`, in a collision method before its network | `feature_denormalize`, after the network, maps the output | Any. One that can hold an output side, where the method denormalizes its output |

`normalize_units_data` is called in the bracket of a solver and of a collision. A
collision passes `data=accepts_data_normalization`, which is `False` on every collision
today.

### A scheme is a class

There are two base classes. The second adds the inverse.

```python
# neurde/normalization/scheme.py   (new)


class Normalization[ConfigT: NormalizationConfigBase](nn.Module):
    """One normalization method. One object holds every fit variable of one model."""

    fits: ClassVar[bool] = False
    """Whether the scheme has statistics that the pre-pass fits once and then freezes."""

    separate_output: ClassVar[bool] = False
    """Whether the scheme can denormalize a quantity other than the one it normalized."""

    def __init__(
        self,
        config: ConfigT,
        *,
        channels: int,
        numeric: Numeric,
        output_channels: int | None = None,
        denormalizes: bool = True,
    ) -> None:
        """
        channels:        the channels of what is normalized (the input side).
        output_channels: the channels of what is denormalized, when that is another
                         quantity with statistics of its own (the output side). None:
                         there is one side, and `denormalize` undoes `normalize`, as a
                         data normalization needs.
        denormalizes:    False switches the denormalization off: `denormalize` returns
                         its argument, and there is no output side.
        """
        super().__init__()
        self.config, self.numeric, self.denormalizes = config, numeric, denormalizes
        self.has_output_side = denormalizes and output_channels is not None
        ...  # only when `fits`: for each side, a `fitted` buffer and a reservoir of cells

    # ---- the transform: the one method every scheme writes ----
    def normalize(self, x: Tensor, *, output: bool = False) -> Tensor:
        """Normalize x. `output=True` uses the statistics of the output side."""
        raise NotImplementedError

    # ---- the fit: written once, here ----
    def is_fitted(self, *, output: bool = False) -> bool: ...  # the flag of one side

    @property
    def needs_fit(self) -> bool: ...  # `fits`, and a side is not fitted

    def observe(
        self, x: Tensor, output: Tensor | None = None, *, cells_per_batch: int
    ) -> None:
        """Keep random cells of one train batch, for each side that is not fitted yet."""
        ...  # A fitted side is frozen and is skipped. An `output` is refused when the
        # object has no output side.

    def fit(self) -> list[str]:
        """Fix the statistics of each side that observed cells. Return phrases for the log."""
        ...  # For each side with cells: fit_statistics(cells, output=...), then mark it
        # fitted. A side that is not fitted and observed nothing is left as it is,
        # and its phrase says so.

    def fit_statistics(self, cells: Tensor, *, output: bool) -> str:
        """Set the statistics of one side from cells of shape (channels, N). Return a phrase."""
        raise NotImplementedError  # only a scheme with `fits = True` writes it


class InvertibleNormalization[ConfigT: NormalizationConfigBase](Normalization[ConfigT]):
    """A scheme with a denormalization. It can be a data normalization too."""

    def denormalize(self, z: Tensor) -> Tensor:
        """Map z back with the statistics of the output side, or of the one side. Return `numeric.dtype`."""
        raise NotImplementedError
```

- **One rule covers the data and the feature normalization.** `denormalize` uses the
  statistics of the output side. For a data normalization the same variable goes in and
  comes out, so there is one side and `denormalize` undoes `normalize`. A model whose
  network writes another quantity builds its feature normalization with
  `output_channels`, and the same object then fits and holds a second set of statistics.
- **A scheme says whether it can hold an output side,** with the class attribute
  `separate_output`. `robust_asinh`, `mean_center_std` and `none` can. `batch` cannot, because
  its `denormalize` undoes the most recent `normalize`. The refusal is in one place,
  `normalization_class` (below).
- **One signature for every scheme.** Every scheme writes `normalize(x, *, output=False)`,
  and a scheme that fits writes `fit_statistics(cells, *, output)`. The base class calls
  `fit_statistics` once for each side, so a scheme computes the statistics of one tensor
  at a time. `output=True` only reaches a scheme that was built with an output side. The
  fourth revision wrote three different signatures, and the second review showed that the
  fit of `mean_center_std` then raises a `TypeError` (finding 3).
- **A fitted side is frozen.** `observe` skips it, so a pretrained model whose output has
  no fit yet keeps the feature statistics that its weights were trained on. This is
  today's rule (`learned_scale.py:311-316, 318-323`), and
  `tests/training/test_fitting.py:132` tests it. The fourth revision did not state it, and
  the second review measured the result: a fitted centre and scale of 0.25 and 7.0 were
  overwritten (finding 1).
- **What an unfitted side does,** for every scheme that fits:
  - The input side passes through. `normalize` returns its argument until the input side
    is fitted, and so does `denormalize` when there is one side. This is today's front
    end.
  - The output side always applies its formula, with a scale that starts at 1. This is
    today's chart, in both directions (`ScaleChart.forward` and `ScaleChart.state`,
    `learned_scale.py:139-173`).
- **Three cases of `denormalize`,** which every scheme that has one follows:

  | Built with           | Who builds it so                                  | `denormalize(z)` returns   |
  | -------------------- | ------------------------------------------------- | -------------------------- |
  | no `output_channels` | A solver, for its data normalization              | The inverse of `normalize` |
  | `output_channels`    | A collision method that denormalizes its output   | The map of the output side |
  | `denormalizes=False` | The same method, with `denormalize_output: false` | `z`, in the physics dtype  |

- **`denormalize` returns the physics dtype.** A network under mixed precision writes
  another dtype, and today's chart casts its argument once (`learned_scale.py:150-152`).
  The cast is inside `denormalize`, so no model writes it. The second review measured a
  forgotten cast: for a float32 output and a fitted scale of `1e-5`, the departure is
  wrong by 0.5 % in the median, with no error (finding 12).

`Reservoir` and the robust statistics stay in `robust.py`, unchanged.

**The settings of the pre-pass belong to the model, not to a scheme.** `fit_batches` and
`cells_per_batch` are in `FrontEndConfig` today, and the chart borrows the second. They
become two fields of `LearnedScaleCollision`, the config of the collisions that the
pre-pass can reach. A scheme's config then holds only what defines the scheme. The
pre-pass has one length, and `observe` is handed the number of cells.

### Schemes register, as collisions and filters do

The classes are in `neurde/normalization/`. Their configs are in `neurde/config/`, because
the collision configs use them as defaults and the config layer may not import upward
(`tests/contracts/test_layering.py`). Collisions and filters are split the same way.

```python
# neurde/config/common/normalization.py
# NormalizationType and FrontEndConfig stay until the step that removes their last user.


class NormalizationConfigBase(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    type: str


NORMALIZATION_CONFIGS = Variants("normalization", NormalizationConfigBase)
NormalizationConfig = Annotated[
    SerializeAsAny[NormalizationConfigBase],
    BeforeValidator(NORMALIZATION_CONFIGS.validate),
]


@NORMALIZATION_CONFIGS.register
class NoNormalizationConfig(NormalizationConfigBase):
    type: Literal["none"] = "none"


@NORMALIZATION_CONFIGS.register
class BatchNormalizationConfig(NormalizationConfigBase):
    type: Literal["batch"] = "batch"
    per_channel: bool = False  # today's `channel_dependent` argument of Normalize


@NORMALIZATION_CONFIGS.register
class MeanCenterStdConfig(NormalizationConfigBase):
    type: Literal["mean_center_std"] = "mean_center_std"


@NORMALIZATION_CONFIGS.register
class RobustAsinhConfig(NormalizationConfigBase):
    type: Literal["robust_asinh"] = "robust_asinh"
```

```python
# neurde/normalization/scheme.py   (same file as the base classes)

NORMALIZATION_REGISTRY: dict[str, type[Normalization[Any]]] = {}


def register_normalization(name: str):
    """Return a decorator that registers a scheme class under the `type` of its config."""
    ...  # the body of `register_filter`: refuse a non-subclass and a duplicate name


def normalization_class(
    config: NormalizationConfigBase,
    *,
    invertible: bool = False,
    separate_output: bool = False,
) -> type[Normalization[Any]]:
    """Find the class that `config.type` names, and refuse one that cannot do what the caller needs."""
    ensure_package_plugins(
        "neurde.normalization"
    )  # also loads plugins that are not Neurde's
    cls = NORMALIZATION_REGISTRY.get(config.type)
    if cls is None:
        raise ValueError(unknown_tag_message("normalization type", config.type, ...))
    if (invertible or separate_output) and not issubclass(cls, InvertibleNormalization):
        raise ValueError(
            f"the {config.type!r} normalization has no denormalize, so it can only normalize "
            f"the features of a model that does not denormalize its output. "
            f"Schemes with a denormalize: {...}"
        )
    if separate_output and not cls.separate_output:
        raise ValueError(
            f"the {config.type!r} normalization cannot denormalize an output that is not "
            f"what it normalized, and this model needs that. Schemes that can: {...}"
        )
    return cls
```

- **Who passes what.** A solver asks for its data normalization with `invertible=True`. A
  model asks for its feature normalization with `separate_output=True` when it
  denormalizes its output, and with neither argument otherwise.
- **The compose check of a run calls `normalization_class` too,** with the same arguments,
  so a wrong scheme is refused before a job starts. It is one function in
  `neurde/runtime/run_checks.py`, beside `_each_collision_accepts_its_filter`
  (`run_checks.py:201-219`), and it reads `output_channels` from the collision class. It
  also refuses a scheme with `fits = True` as the data normalization of a solver
  ([below](#what-normalize-becomes)).

A config holds a block. `{type: none}` switches a normalization off, for both keys, and
`null` is not accepted. This is today's `normalization: none`, and the value `"none"`
of the carrier's tag is then the `type` of the scheme that was applied.

```yaml
# The run (the solver).  Today:  normalization: batch   (the default is `none`, as today)
data_normalization:
  type: batch

# A learned collision.  Today:  front_end: {transform: asinh, fit_batches: 16, cells_per_batch: 65536}
collision:
  type: entropic
  method: mlp
  fit_batches: 16
  cells_per_batch: 65536
  feature_normalization:
    type: robust_asinh
# Today's  front_end: {transform: none}  becomes  feature_normalization: {type: none}
```

### The four schemes

`batch` and `robust_asinh` keep their arithmetic line for line. `mean_center_std` and `none` are
new.

```python
# neurde/normalization/scheme.py   (same file as the base classes)


@register_normalization("none")
class NoNormalization(InvertibleNormalization[NoNormalizationConfig]):
    """Return the input. It switches a normalization off, and a model still has an object to call."""

    separate_output = True  # it holds no statistics

    def normalize(self, x, *, output=False):
        return x

    def denormalize(self, z):
        return z.to(self.numeric.dtype)
```

```python
# neurde/normalization/batch.py   (the arithmetic of today's feature.py)


@register_normalization("batch")
class BatchStandardization(InvertibleNormalization[BatchNormalizationConfig]):
    """(x - mean) / std: batch statistics in training, running statistics in eval."""

    # buffers: the running mean and standard deviation, named by RUNNING_STAT_NAMES

    def normalize(self, x, *, output=False):
        use_running = not self.training and self.has_running
        stats = (
            self.running
            if use_running
            else batch_statistics(x, self.config.per_channel)
        )
        self.applied = stats  # what `denormalize` undoes
        if self.training:
            self.blend_running(stats)  # moving average, momentum 0.1
        return (x - stats.mean) / floor_at_eps(stats.std)

    def denormalize(self, z):
        stats, self.applied = self.applied, None
        return z * floor_at_eps(stats.std) + stats.mean
```

```python
# neurde/normalization/mean_center_std.py   (new)


@register_normalization("mean_center_std")
class MeanCenterStd(InvertibleNormalization[MeanCenterStdConfig]):
    """(x - mean) / std for each channel, with the statistics of the train split, frozen."""

    fits = True
    separate_output = True
    # buffers: mean (C,) starts at 0, std (C,) starts at 1. With an output side:
    # output_mean (K,) starts at 0, output_std (K,) starts at 1.

    def fit_statistics(
        self, cells, *, output
    ):  # cells: (C, N); the same rule for both sides
        cells = torch.where(
            torch.isfinite(cells), cells, torch.nan
        )  # ignore what is not finite
        mean = cells.nanmean(dim=1).nan_to_num(0.0)  # a channel with no finite cell: 0
        std = (cells - mean[:, None]).square().nanmean(dim=1).sqrt()
        std = torch.where(std > 0.0, std, 1.0)  # a constant or empty channel: 1
        ...  # copy into the buffers of the side; return "<C> standard deviations in [lo, hi]"

    def normalize(self, x, *, output=False):
        mean, std = self.statistics(x, output=output)  # one place picks the side
        return (x - mean) / std

    def denormalize(self, z):
        if not self.denormalizes:
            return z.to(self.numeric.dtype)  # switched off
        mean, std = self.statistics(z, output=self.has_output_side)
        return z.to(std.dtype) * std + mean  # descale, then add the mean back
```

```python
# neurde/normalization/robust_asinh.py   (today's front_end.py)


@register_normalization("robust_asinh")
class RobustAsinh(InvertibleNormalization[RobustAsinhConfig]):
    """
    Compress heavy-tailed quantities for a network to read, and retrieve one from what it writes.

    normalize:    z = asinh((x - center) / scale): linear near the centre, logarithmic far from it.
    denormalize:  x = center + scale * sinh(z): a decade of x for each 2.3 units of z.
    """

    fits = True
    separate_output = True
    # buffers: center (C,) starts at 0, scale (C,) starts at 1. With an output side:
    # output_scale (K,) starts at 1. The output side has no centre.

    def fit_statistics(self, cells, *, output):
        ...  # input side:  center, scale = robust_center_scale(cells)     (front_end.py today)
        # output side: scale = robust_scale(cells.abs())              (ScaleChart.fit today)

    def normalize(self, x, *, output=False):
        if not output and not self.is_fitted():
            return x  # unfitted features pass through
        center, scale = self.statistics(x, output=output)  # one place picks the side
        return torch.asinh((x - center) / scale)

    def denormalize(self, z):  # new
        if not self.denormalizes:
            return z.to(self.numeric.dtype)  # switched off
        if not self.has_output_side and not self.is_fitted():
            return z  # undoes the pass-through
        center, scale = self.statistics(z, output=self.has_output_side)
        z = z.to(scale.dtype).clamp(
            -COORDINATE_LIMIT, COORDINATE_LIMIT
        )  # the chart's cast and guard
        return center + scale * torch.sinh(z)
```

Notes on the schemes:

- **The two tests on `is_fitted` in `RobustAsinh` are the rule for an unfitted side**
  ([above](#a-scheme-is-a-class)), written where it acts. `MeanCenterStd` needs no test:
  its starting statistics (0 and 1) already return the argument.
- **What the output side holds differs between the two schemes that fit.**
  - `robust_asinh` holds a scale and no centre. This is today's chart: the scale is the
    median of $|\alpha_{teacher} - \alpha_0|$, and a network output of zero is the
    model's default (BGK).
  - `mean_center_std` holds a mean and a standard deviation, those of the target, and its
    `denormalize` descales and adds the mean back (answer 18). A network output of zero is
    then the mean of the teacher's departure, not BGK.
- **`mean_center_std` follows the guards of `robust.py`** (`robust.py:140-149, 164-166`): cells
  that are not finite are ignored, a channel with no finite cell gets the mean 0, and a
  constant channel gets the standard deviation 1. The second review measured what happens
  without them: a constant channel gives `4.5e12`, and one infinite cell gives `nan`
  (finding 10).
- **`none` switches a normalization off.** A model that calls
  `self.feature_normalize(...)` always has an object to call. On a model that
  denormalizes its output, `none` means that the network writes the quantity itself.
- **`batch.denormalize` undoes the most recent `normalize`.** Today's `_feature_stats`
  has the same limit. As a feature normalization, `batch` keeps the statistics of the last
  batch until the next call, because nothing calls `denormalize` there.
- **`RobustAsinh.denormalize` restores to rounding, not bit for bit,** and only for
  $|x - m|/s$ below $\sinh 30 \approx 5.3 \times 10^{12}$, where the guard starts to act.
  The inverse of $z = \operatorname{asinh}((x - m)/s)$ is $x = m + s \sinh z$.
- **`RobustAsinhConfig` has no key.** The fourth revision had a `center` key for a fixed
  centre. It served a second object for the output, which answer 13 removed (finding 17).

**All four schemes are invertible.** The "feature only" rule has no shipped example. A
scheme that loses information is the kind it is for. This is an illustration of how a
user adds one, and is not part of the build:

```python
# In the user's package: the config, registered in the config registry
@NORMALIZATION_CONFIGS.register
class RobustClipConfig(NormalizationConfigBase):
    type: Literal["robust_clip"] = "robust_clip"
    limit: float = 5.0


# The class, registered in the class registry
@register_normalization("robust_clip")
class RobustClip(Normalization[RobustClipConfig]):  # no denormalize: feature only
    fits = True

    def fit_statistics(self, cells, *, output): ...  # median and MAD
    def normalize(self, x, *, output=False):
        center, scale = self.statistics(x, output=output)
        return ((x - center) / scale).clamp(-self.config.limit, self.config.limit)
```

`data_normalization: {type: robust_clip}` is refused with the first message of
`normalization_class`, and so is `feature_normalization: {type: robust_clip}` on a model
that denormalizes its output. On any other model it works.

### What `Normalize` becomes

`Normalize` loses the arguments `normalization_type` and `channel_dependent` and the
arithmetic of the batch method. It gains one config argument, the member `feature_norm`,
one function for each type and operation, and the fit.

```python
# neurde/normalization/normalize.py


class Normalize(nn.Module):
    def __init__(
        self,
        *,
        context,
        data_normalization: NormalizationConfigBase = NoNormalizationConfig(),
        logger=None,
    ) -> None:
        ...
        self.data_normalization_config = data_normalization
        self.data_normalizations = nn.ModuleDict()  # one scheme for each variable
        self.feature_norm: Normalization[Any] | None = (
            None  # None: the model has no features
        )

    @property
    def has_data_normalization(self) -> bool:
        return self.data_normalization_config.type != "none"

    # ---------- one function for each type and operation (answer 21) ----------

    def unit_normalize(
        self, fields: Fields, applied: AppliedNorms
    ) -> (
        None
    ): ...  # today's unit loop of `normalize`: each consumed partition, by its unit tag

    def unit_denormalize(
        self, fields: Fields, applied: AppliedNorms
    ) -> (
        None
    ): ...  # today's unit loop of `denormalize`: the partitions in `applied.units`

    def data_normalize(self, fields: Fields, applied: AppliedNorms) -> None:
        if not self.has_data_normalization:
            return
        for partition in self.consumes:
            carried = fields.data_normalization[partition]  # the data tag
            if carried == "none":
                for name, value in ...:  # the variables of the partition that are data
                    scheme = (
                        ...
                    )  # from `self.data_normalizations`. At the first call it
                    # is created, with `.train(self.training)`.
                    view[name] = scheme.normalize(value)
                    applied.data.add((partition, name))
                fields.data_normalization[partition] = (
                    self.data_normalization_config.type
                )
            elif carried != self.data_normalization_config.type:
                raise ValueError(
                    ...
                )  # another scheme normalized it: this model cannot read it
            # Otherwise an outer bracket already normalized it. Nothing is applied or recorded.

    def data_denormalize(self, fields: Fields, applied: AppliedNorms) -> None:
        ...  # each variable in `applied.data`: `scheme.denormalize(value)`. Then the tags of
        # their partitions go back to "none".

    def feature_normalize(self, x: Tensor, *, output: bool = False) -> Tensor:
        return self.feature_norm.normalize(x, output=output)

    def feature_denormalize(self, z: Tensor) -> Tensor:
        return self.feature_norm.denormalize(z)

    # ---------- units and data together: the bracket of a whole model call (answer 22) ----------

    def normalize_units_data(
        self, fields: Fields, *, data: bool = True
    ) -> AppliedNorms:
        applied = AppliedNorms(...)
        self.unit_normalize(fields, applied)
        if data:
            self.data_normalize(fields, applied)
        ...  # the context moves last, as today, so a refused carrier leaves it where it was
        return applied

    def denormalize_units_data(self, fields: Fields, applied: AppliedNorms) -> None:
        self.data_denormalize(fields, applied)
        self.unit_denormalize(fields, applied)

    # ---------- building the feature normalization ----------

    def build_feature_norm(
        self,
        config: NormalizationConfigBase | None,
        *,
        channels: int,
        output_channels: int | None = None,
        denormalizes: bool = True,
    ) -> None:
        """Called once by the model, after it knows its feature channels (fact 3)."""
        if config is not None:  # None: the model's config has no such field
            cls = normalization_class(
                config, separate_output=output_channels is not None
            )
            self.feature_norm = cls(
                config,
                channels=channels,
                numeric=self.numeric,
                output_channels=output_channels,
                denormalizes=denormalizes,
            )

    # ---------- the fit of the feature normalization ----------

    @property
    def needs_fit(self) -> bool:
        return self.feature_norm is not None and self.feature_norm.needs_fit

    def feature_observe(
        self, features: Tensor, output: Tensor | None = None, *, cells_per_batch: int
    ) -> None:
        """Keep cells of one train batch: of the features, and of what the output side is fitted to."""
        self.feature_norm.observe(features, output, cells_per_batch=cells_per_batch)

    def feature_fit(self) -> str:
        """Fit what was observed. Return one line for the log."""
        return ", ".join(self.feature_norm.fit())
```

Notes:

- **The six functions.** The unit and the data functions act on the carrier and write
  what they did into `applied`. The two feature functions act on a tensor and are one
  line each: they call the scheme object in `self.feature_norm`. The maintainer's code
  rules forbid a wrapper that only renames, and answer 21 makes these two a stated
  exception, so that every type has the same two function names on `Normalize`.
- **One loop becomes two.** Today one loop over the partitions converts the units of a
  partition and then normalizes its data (`normalize.py:382-398`). Now `unit_normalize`
  runs over all partitions, and then `data_normalize` does. The result is the same,
  because the data normalization of a partition reads only that partition, after its
  own units are converted.
- **"Not normalized twice" is now code** (answer 3). On `main` the data tag is written and
  never read (`normalize.py:395-398`). The second review called `normalize` twice under
  `batch`: the second call normalized again, and after the two `denormalize` calls the
  largest error was 6.5 on values between 5 and 7 (finding 8). With the test in
  `data_normalize`, an
  inner bracket leaves a partition that an outer bracket already normalized, and records
  nothing, so its `denormalize` also leaves it. No collision is affected today, because
  none has a data normalization.
- **`LearnedComponent.needs_fit` is deleted.** It returns `False` and comes before
  `Normalize` in the method resolution order, so it would hide the property above
  (`learned.py:60-68`).
- **Who holds what of the fit** (answer 24):

  | Piece                                                      | Where                                                   |
  | ---------------------------------------------------------- | ------------------------------------------------------- |
  | Sampling cells, the statistics, the `fitted` flags         | The scheme class (`Normalization.observe`, `fit`)       |
  | The entry points, named like the other feature functions   | `Normalize.needs_fit`, `feature_observe`, `feature_fit` |
  | Reading train batches and handing over the two tensors     | The pre-pass, `training/fitting.py`                     |
  | Which recorded quantity the output of a network stands for | The pre-pass, `training/fitting.py` (answer 25)         |

  The fifth revision had a hook `fit_inputs` on `Normalize`, written by `LearnedCollision`,
  which built the two tensors. The pre-pass now builds them: it is the one place that
  holds both the fields and the target of a batch, and it already handles learned
  collisions only.

- **What the bracket keeps from today.** The loop over the variables of a partition keeps
  its two exclusions: time keys (`feature.excluded`) and leaves that are not
  floating-point tensors of two or more dimensions (`feature.is_normalizable`). Both
  functions move into `normalize.py`, because they say which variables are data, not how
  a scheme acts. `AppliedNorms.data` records the variables that the call normalized, not
  the partitions, so that a variable written later is not restored by mistake.
- **The `batch` scheme on a solver creates its statistics at the first call, as today.**
  - _The mode._ A new PyTorch module starts in training mode. The scheme is therefore
    created with `.train(self.training)`, the mode of the model that holds it. Without
    this, a model in evaluation mode would record running statistics at its first call,
    which `main` does not do (finding 9, measured on a prototype).
  - _The key._ The key of a variable in `self.data_normalizations` is the name that
    today's `running_buffer_names` builds from the partition and the variable
    (`feature.py:166`). It holds the partition, and it has no `/` and no `.`, which a
    module name may not contain.
  - _The load hook_ `_register_running_buffers` stays, with the new key names. It still
    creates what a checkpoint is about to fill, and still refuses a checkpoint whose
    shapes disagree with `per_channel`.
  - _The broadcast across ranks._ `runtime/distributed/ddp.py` finds the running
    statistics by the last part of a buffer's name (`ddp.py:39, 57`). The constant stays
    in `ddp.py`, as `RUNNING_STAT_NAMES`, and `batch.py` imports it. The import cannot go
    the other way: `neurde.runtime.distributed` is a layer below `neurde.normalization`,
    and the second review ran the layering scan with it (exit code 1, finding 6). The two
    names are `data_running_mean` and `data_running_std`. They must not be `running_mean`
    and `running_var`, which PyTorch's own `BatchNorm` layers use
    (`surrogate/models/cno.py:127`, `utils/ml/unet.py:42-44`).
- **A scheme that fits is refused as the data normalization of a solver, for now.** The
  pre-pass fits a model that trains alone, and a solver has none. The compose check says
  so. `batch` needs no fit and works as today.

### The pre-pass

`fit_learned_models` stops naming `LearnedScale` and `front_end`.

```python
# neurde/training/fitting.py

core = solver_of(model)
...  # the warning for an unfitted learned collision inside a solver stays (see below)
if not isinstance(core, LearnedCollision) or not core.needs_fit:
    return
seen = 0
with torch.no_grad():
    for batch in islice(loader, core.config.fit_batches):
        sample = complete(batch.to(device))
        fields = sample.live_input(model)
        with core.normalized(fields, is_normalized=False), core.measuring(fields):
            features = core.build_features(
                fields
            )  # as the collision method builds them
        has_output = (
            core.feature_norm.has_output_side
        )  # `deq` has none, and is not asked
        output = core.output_target(sample.target) if has_output else None
        core.feature_observe(
            features, output, cells_per_batch=core.config.cells_per_batch
        )
        seen += 1
if seen == 0:
    logger.warning("the train loader has no batch to fit on")
    return
logger.info(f"Fitted {type(core).__name__} on {seen} batches: {core.feature_fit()}")
```

- **The pre-pass builds the features as today's `LearnedScale.observe` does**
  (`learned_scale.py:311-313`): inside the unit bracket and the `measuring` bracket, from
  the whole grid, before any gathering of acting cells. The fitted statistics then stay
  those of `main`.
- **It asks for a target only when the object has an output side.** `deq` and
  `paper_entropy_root_deq` inherit `output_target` from their type base and have no
  output side. The fourth revision handed their target to an object with no buffer for
  it, and the second review's prototype raised an `AttributeError` there (finding 3).
- **It always builds the features,** also in the rare case that only the output side
  still needs a fit. The rule that a fitted side is frozen then lives in one place,
  `Normalization.observe`. Today's code skips the build in that case.
- **There is one pass, as today.** With a dataset that has no teacher scale, the output's
  scale stays at 1 and the log says so, as today. `needs_fit` then stays true, so the next
  start reads the batches again and leaves the fitted features alone. That is also today's
  behaviour (second review, script `prepass.py`).
- **The warning inside a solver** (`fitting.py:69-78`) tells the user to pretrain the
  collision alone. It gives that advice only for a collision that can train alone, which
  is the test of `run_models.py:424`. The tau net cannot. Its config now defaults to
  `feature_normalization: {type: none}`, so with its defaults it gives no warning, as on
  `main` ([the tau net](#learnedscale-is-deleted), finding 15).
- **One model draws different random numbers in training.** `paper_entropy_root_deq`
  runs a pre-pass on `main`, because its unused chart counts as unfitted. After the change
  it has nothing to fit and runs none. With data read from file, the pre-pass moves the
  global random state (measured on `main` by the second review), so a training run of
  that model with the same seed can differ afterwards. Its forward and its gradients do
  not change. This is an accepted difference (finding 16).

### `LearnedScale` is deleted

`LearnedScale` was made on 2026-12-22 (commit `203cba2`) to hold the code that the learned
entropic and the learned KBC collisions had word for word in common. That code is five
unrelated things:

| What `LearnedScale` holds                                 | Lines     | Where it goes                                                                                          |
| --------------------------------------------------------- | --------- | ------------------------------------------------------------------------------------------------------ |
| The constructor: checkpoints, precision, device           | `238-267` | `LearnedCollision`, the one constructor of every learned collision                                     |
| The front end: building it, `observe`, `fit`, `needs_fit` | `300-340` | `Normalize` (the member `feature_norm` and the entry points of the fit) and the pre-pass (the tensors) |
| `arm_network`: keep the statistics in the physics dtype   | `343-356` | `LearnedCollision.arm_network`, one body for the learned collisions                                    |
| `per_cell_scale`: run a network on one cell at a time     | `269-298` | The function `run_per_cell`, without the front end and the chart                                       |
| The chart, and what it is fitted to                       | `81-209`  | The output statistics of the model's one `robust_asinh` object; the bound in `utils/ml/layers.py`      |

`ScaleChart` and the file `learned_scale.py` go with it.

```python
# collisions/common/learned_collision.py   (replaces learned_scale.py)

class LearnedCollision[ConfigT: CollisionConfigBase](LearnedComponent, BaseCollision[ConfigT]):
    """A collision with trained weights. It holds the one constructor of all of them."""

    def __init__(self, config, *, context, logger, lattices=None, lattice_config,
                 site=NO_CHECKPOINTS) -> None:
        super().__init__(config, context=context, logger=logger, lattices=lattices)
        self.checkpoints = ComponentCheckpoints(self, site=site, ...)
        self.precision = PrecisionPolicy(physics=self.numeric.dtype)
        # A config class with no such field gives none (`Corbetta`), as a config with no
        # inputs gives an empty input spec (`resolve_input_spec`, input_spec.py:353-358).
        self.build_feature_norm(
            getattr(config, "feature_normalization", None),
            channels=self.input_feature_channels(),
            output_channels=self.output_channels,
            denormalizes=getattr(config, "denormalize_output", True),
        )
        self.to(self.numeric.device)

    output_channels: ClassVar[int | None] = None
    """The channels of what the network writes, when the feature normalization denormalizes it."""

    @override
    def arm_network(self, policy: PrecisionPolicy) -> None:
        """Cast the network to its dtype. The schemes and the model's own buffers stay in the physics dtype."""
        ...  # the body of today's LearnedScale.arm_network, with `self.feature_norm` for the two names


def run_per_cell(collision: LearnedCollision[Any], network: nn.Module, features: Tensor,
                 *, flops: str) -> Tensor:
    """Run a per-cell network on features (B, C, *cells). Return its first output, (B, 1, *cells)."""
    ...  # the body of today's per_cell_scale, without its first line and without the chart


```

- **The `getattr` hides no misspelling of a YAML key.** The config classes forbid
  unknown keys (`extra="forbid"`), so a misspelled key is refused when the config is
  read. The default is reached only by a config class that has no such field.
- **The class holds no function of the fit** (answer 24). It holds the constructor, the
  class attribute `output_channels` and `arm_network`, which is about precision: it keeps
  the statistics in the physics dtype when the network is cast.
- **The name `output_channels`** is also an instance attribute of the surrogate network,
  where it is a list (`surrogate/network.py:167`). A surrogate is not a
  `LearnedCollision`, so the two never meet.

**One object, two sets of fit variables** (answer 13). The `RobustAsinh` of a model
holds what it needs for both ends of the network:

|                 | For what the network reads        | For what the network writes                            |
| --------------- | --------------------------------- | ------------------------------------------------------ |
| Buffers         | `center`, `scale`                 | `output_scale` (the centre is zero, which is BGK)      |
| Channels        | One for each feature channel      | One                                                    |
| Fitted to       | The features of the train batches | `entropic_scale` of the target, less its initial value |
| The model calls | `normalize`, before the network   | `denormalize`, after the network                       |

The bound of eq. (3) has no statistics and is not a normalization. It is two general
functions beside the network layers that already live in `utils`:

```python
# neurde/utils/ml/layers.py   (existing file)
def interval_width(delta: Tensor, lower: float, init: float, upper: float) -> Tensor:
    """The distance from `init` to the end of the interval, on the side `delta` points to."""
    return torch.where(delta < 0.0, init - lower, upper - init)


def bound_to_interval(delta: Tensor, lower: float, init: float, upper: float) -> Tensor:
    """Keep `init + delta` inside [lower, upper], smoothly: init + w tanh(delta / w)."""
    width = interval_width(delta, lower, init, upper)
    return init + width * torch.tanh(delta / width)
```

What is left in the collisions is what only they know: that their network writes one
number to denormalize, and which target it is fitted to. Each of the two type bases says
so in four lines:

```python
# entropic/entropic.py
class LearnedEntropicBGK[ConfigT](LearnedCollision[ConfigT], EntropicBGK[ConfigT]):
    """The entropic collision whose network writes `alpha` as a heavy-tailed departure from BGK."""

    output_channels = 1

    def output_target(self, target: PhysicsBuckets) -> Tensor | None:
        """The recorded quantity that the output of the network stands for, or None when the batch has none."""
        teacher = target.mesoscopic.get("entropic_scale")
        return (
            None
            if teacher is None
            else teacher.to(dtype=self.numeric.dtype) - self.config.scale_bounds[1]
        )


# kbc/kbc.py
class LearnedKBC[ConfigT](
    LearnedCollision[ConfigT], KBC[ConfigT]
): ...  # the same two members, for `gamma`
```

- **The fit stays the pre-pass.** The constructor of a collision receives no data, and
  its `forward` receives the input fields only. The teacher's scale is a target of the
  dataset, which the trainer holds.
- **These models need a scheme that can hold an output side** (`separate_output`).
  `robust_asinh`, `mean_center_std` and `none` can, and `normalization_class` refuses the
  rest. One object means one scheme for both sides, so the choice of a scheme sets both
  (answers 18 and 20). Here $y$ is what the network writes, and `bound` is
  `bound_to_interval`:

  | `feature_normalization` | The network reads    | The scale from $y$                                                                                | With `denormalize_output: false` |
  | ----------------------- | -------------------- | ------------------------------------------------------------------------------------------------- | -------------------------------- |
  | `robust_asinh`          | `asinh((x - m) / s)` | `bound(σ sinh y)`, which is today's chart                                                         | `bound(y)`                       |
  | `mean_center_std`       | `(x - mean) / std`   | `bound(μ + s y)`, with `μ` and `s` the mean and the standard deviation of the teacher's departure | `bound(y)`                       |
  | `none`                  | `x`                  | `bound(y)`                                                                                        | `bound(y)`                       |

  The fourth revision allowed `robust_asinh` only. The second review pointed out that the
  second scheme then had one likely user, `deq`, against the maintainer's "any
  normalization function just for the features" (finding 4).

- **The denormalization can be switched off** (answer 20). `LearnedScaleCollision` gains
  the key `denormalize_output`, `True` by default, beside `feature_normalization`. With
  `false`, the object holds and fits no output side, and its `denormalize` returns what the
  network wrote, in the physics dtype. No method changes: each still calls
  `self.feature_denormalize(y)`.
  - _Why the key is beside the block and not in it_ (the plan author's call): a data
    normalization is always undone, and a scheme without a `denormalize` has nothing to
    switch, so the key would have no meaning in two of the three places a scheme's block
    appears.
  - _It is part of the checkpoint interface,_ because it changes the function that the
    weights compute.
- **One combination of `main` is lost.** Today `front_end.transform: none` switches the
  input transform off and keeps the fitted chart. With one object that is no longer one
  scheme. No shipped model file uses it on a model with a chart
  (`models/entropic_paper_entropy_root_deq.yaml` sets it, and that model has no chart).
  One test builds it (`tests/checkpoints/test_interface.py:150-167`) and changes to
  `feature_normalization.type=none`.

How the classes line up afterwards:

```python
class CNN(LearnedEntropicBGK[EntropicCNNCollision])
class KBCMLP(LearnedKBC[KBCMLPCollision])
class DEQ(LearnedEntropicBGK[EntropicDEQCollision])         # its config pins denormalize_output to False
class TauNet(LearnedRelaxationRate[TauNetCollision])        # LearnedRelaxationRate(LearnedCollision, BaseCollision)
class Corbetta(FullyLearned[CorbettaCollision])             # FullyLearned(LearnedCollision, BaseCollision)
```

- **`LearnedEntropicBGK` and `LearnedKBC` stay,** and they are no longer empty. Each
  holds the two members above. They are the glue of one collision type and hold no
  arithmetic. The two bodies are the same word for word, because both types read
  `entropic_scale`. The second review counts that as one rule with two sources (finding
  13). Answer 11 keeps code this specific out of `collisions/common`, and the maintainer
  decided to keep the two copies, with a test that they agree (answer 16).
- **`deq` and `paper_entropy_root_deq` pin `denormalize_output` to `False` in their config
  classes** (`denormalize_output: Literal[False] = False`), because they map their output
  in their own way (`deq.py:185`, `paper_entropy_root_deq.py:270`) and never call
  `denormalize`. They hold no output side, are not asked for a target, and wait for no fit
  of one. That is answer 6. The fifth revision did this with a class attribute
  (`output_channels = None`). The key of answer 20 now does it, so there is one mechanism.
- **`LearnedCollisionBase` is renamed `FullyLearned`.** It is the base of the `learned`
  type, in which a network computes the collision whole. Its name is one word from the
  new `LearnedCollision`, and the configs already follow the pattern
  (`FullyLearnedCollision` is its config). It loses its copy of the constructor
  (decided, answer 8).
- **The config class `LearnedScaleCollision` stays.** It holds the inputs, the interval
  with its one validator and its `scale_bounds` property, and
  `run_models.py:424, 428` uses it to say which collisions train alone. Its `front_end`
  field becomes `feature_normalization`, with `fit_batches` and `cells_per_batch` beside
  it. `Corbetta`'s config gains no key.
- **The tau net's config says what happens today.** `LearnedRelaxationRateCollision`
  gains `feature_normalization` with the default `{type: none}`, and no `fit_batches` or
  `cells_per_batch`. Nothing can fit its front end: it cannot train alone, and a
  collision inside a solver has no pre-pass. So its features pass through unchanged on
  `main`, and they still do. The fourth revision kept `robust_asinh` there, which would
  have started a warning that the user cannot act on (finding 15).

A method after the change, with the entropic MLP as the example:

```python
# today (entropic/learned/mlp.py:105-117)
features = self.build_features(fields)
cells = self.acting_cells(fields)
if cells is not None and not self.gathers_acting:
    features = torch.where(
        cells, features, 0.0
    )  # no filter: every cell runs, on zeros outside
scale = self.per_cell_scale(
    self.mlp_model, self.gather_acting(features, cells), flops=...
)
fields.mesoscopic["entropic_scale"] = self.scatter_acting(scale, cells, ELBM_BGK_ALPHA)

# after: the model calls the normalization before its network and the denormalization after it
features = self.build_features(fields)
cells = self.acting_cells(fields)
if cells is not None and not self.gathers_acting:
    features = torch.where(cells, features, 0.0)  # unchanged
features = self.feature_normalize(
    self.gather_acting(features, cells)
)  # the model's one object
y = run_per_cell(self, self.mlp_model, features, flops=...)  # the network only
delta = self.feature_denormalize(y)  # the same object
alpha = bound_to_interval(delta, *self.config.scale_bounds)  # the physics interval
fields.mesoscopic["entropic_scale"] = self.scatter_acting(alpha, cells, ELBM_BGK_ALPHA)
```

The other call sites change the same way.

- **`self.front_end(x)` becomes `self.feature_normalize(x)`.** It is written at 10
  places today. The one inside `per_cell_scale` becomes one in each of the two MLP
  methods, so it is written at 11 places afterwards.
- **`self.chart(y)` becomes the two lines of `delta` and `alpha`.** It is written at 11
  places today, and at 12 afterwards, for the same reason: once in each of `MLP`,
  `KBCMLP`, `CNN`, `UNet`, `Swin` and `ViT`, and three times in each of `EntropyRootDEQ`
  and `NativeDEQ` (`entropy_root_deq.py:383, 396, 400`, `native_deq.py:330, 345, 349`).
  In the two DEQ methods it is one expression,
  `bound_to_interval(self.feature_denormalize(latent), *self.config.scale_bounds)`.
- **No helper is added for the repeated expression.** The second review proposed a local
  function in each DEQ file (finding 12). With the cast inside `denormalize` the
  expression is one line, and answers 12 and 14 want each model to make the calls itself.
  This is the plan author's call.

Today the two MLP models have both calls hidden inside the shared `per_cell_scale`. After
the change every model shows them.

### The chart, and the code of the entropic DEQ

The chart computes the scale $\alpha$ from the number $y$ that the network writes
(`learned_scale.py:150-154`). Here $\alpha_0$ is the initial scale (2, which is BGK),
$\sigma$ is fitted to the teacher's scale, and $w$ is the distance from $\alpha_0$ to the
end of the allowed interval:

$$ \alpha = \alpha_0 + w \tanh\!\left(\frac{\sigma \sinh y}{w}\right) \tag{1} $$

Equation (1) is two things written as one:

$$ \delta = \sigma \sinh y \tag{2} $$

$$ \alpha = \alpha_0 + w \tanh(\delta / w) \tag{3} $$

- **Equation (2) is `RobustAsinh.denormalize`** with the centre fixed at zero, acting on
  the departure $\delta = \alpha - \alpha_0$.
- **Equation (3) is `bound_to_interval`.** It has no statistics. It is a bound of the
  physics.

**Is eq. (2) "a means of retrieving heavy tails" from a network output? Yes.** Three
things support the reading of answer 11:

1. _The stated reason of the chart._ The departure is `1e-5` near equilibrium and is
   expected to be a hundred times larger in a shock, and the chart is "exponential in
   `y`, a decade of `delta` per 2.3 units of `y`" (`learned_scale.py:12-30`).
2. _The arithmetic._ `sinh` is the inverse of the `asinh` with which the front end
   compresses heavy-tailed features. For $|y|$ above about 2, $\sinh y \approx
   \tfrac12 e^{|y|}$, and $\ln 10 = 2.30$.
3. _A measurement of the teacher's scale_ (`stability_training_loss_gradients.md`,
   2026-10-13). The median $|\delta|$ is a 0.15 % change of the viscosity, the 99th
   percentile is 8 % and the maximum is 42 %. The root mean square is about 9 times the
   median absolute deviation. After step 1400 the top 1 % of the cells hold 50 to 63 %
   of $\sum \delta^2$.

Two limits of the reading. The fitted $\sigma$ also sets the typical size (about `1e-5`),
which a network needs with or without a tail. And eq. (3) does the opposite of
retrieving a tail: it caps the tail at the ends of the interval.

**What is fitted, and what is not.** The ends of the interval are not fitted. They are
config values (`alpha_min`, `alpha_init`, `alpha_max` are 1, 2 and 3 by default, and so
are those of `gamma`). The one fitted number is $\sigma$, the median over the observed
cells of $|\alpha_{teacher} - \alpha_0|$ (`learned_scale.py:189-209`). Near $y = 0$,
eq. (1) is $\alpha \approx \alpha_0 + \sigma y$, so $\sigma$ is the slope of the chart at the
origin: a network output of size one stands for a departure of typical size.

**Measured: the one object gives the numbers of `main` in every bit.** Both runs were on
CPU.

- _The arithmetic._ The second review wrote a prototype of the one `RobustAsinh` object
  and compared it with today's `FeatureFrontEnd` and `ScaleChart` in 96 settings and
  2,193,600 chart values: the features, the chart, both gradients, the inverse and the
  fit. No value differs in any bit (script `one_object.py`). The first review had measured
  the same for an earlier form with separate pieces (script `chart_split.py`).
- _The models._ All 12 learned methods, two steps each, outputs and parameter gradients,
  fitted and unfitted: 72 of 72 runs with no differing value (script `models12.py`). They
  are 66 distinct settings, because `deq`, `vit` and `corbetta` take no mixed precision.
  The 18 mixed-precision runs only cast the network to float32, because CPU has no real
  mixed precision.

**The code that only the entropic DEQ models use** is the inverse of eq. (3) and the
warm start, which `entropy_root_deq.py:376-380` and `native_deq.py:319-323` both write.
They become two functions in the file that the DEQ models already share:

```python
# collisions/entropic/learned/entropy_root_core.py


def unbound_scale(scale: Tensor, lower: float, init: float, upper: float) -> Tensor:
    """The inverse of `bound_to_interval`: the departure whose bounded scale is `scale`."""
    delta = scale - init
    width = interval_width(
        delta, lower, init, upper
    )  # imported: one formula for the width
    eps = dtype_eps(delta)
    return width * torch.atanh((delta / width).clamp(-1.0 + eps, 1.0 - eps))


def warm_start_state(
    collision: LearnedEntropicBGK[Any], fields: Fields, shape
) -> Tensor:
    """The network coordinate of the last step's scale, or zeros when there is none."""
    previous = fields.mesoscopic.get("entropic_scale")
    if previous is None or previous.shape[0] != shape[0]:
        return collision.numeric.zeros(shape)
    delta = unbound_scale(
        previous.detach().to(dtype=collision.numeric.dtype),
        *collision.config.scale_bounds,
    )
    return collision.feature_normalize(delta, output=True)
```

`normalize(delta, output=True)` always applies its formula, fitted or not, as
`ScaleChart.state` does. The second review measured the other reading, in which the
output side passes through before the fit: the warm start of an unfitted model moves (a
previous scale of 1.2 gives the state -1.0986 where `main` gives -0.9494), and the scale
no longer comes back (finding 2).

### The data normalization of a collision

A collision makes the calls of two normalizations, at two levels of its code:

| Normalization                             | Where the collision calls it                                       | Which collisions                                                         |
| ----------------------------------------- | ------------------------------------------------------------------ | ------------------------------------------------------------------------ |
| Units, then data, and both undone         | `BaseCollision.normalized`, the bracket around the whole `forward` | Every collision. The data part is gated by `accepts_data_normalization`. |
| Feature, and the output's denormalization | The collision method, around its network (answer 17)               | The learned methods that have them today                                 |

Decided (answers 9 and 10): a class boolean on `BaseCollision` gates it, and every
collision of today leaves the boolean at `False`.

**Why.** The first review turned on today's batch method for four collisions and ran each on
one carrier (review, findings 1 to 4, script `data_norm.py`). In every case the result
was wrong and finite, and no error was raised:

| What reads normalized values                                  | What happened                                                                     |
| ------------------------------------------------------------- | --------------------------------------------------------------------------------- |
| The run mask `fluid_mask`, a float mask read as `mask > 0.5`  | A mask with 15 fluid cells of 16 became a mask with 0 fluid cells                 |
| The Newton solve of the entropic scale                        | The scale moved from 2.0 to values between 1.1 and 1.8                            |
| The closed-form `gamma` of KBC                                | `gamma` near `-1e304`                                                             |
| The relaxation that writes `F_collided`                       | `F_collided` stayed normalized (mean `6e-4`, not `0.112`) and was tagged `"none"` |
| A forced step, where `measuring` swaps in another equilibrium | A normalized `F` was compared with a physical `Feq`                               |

`Corbetta` is on the first and the fourth row when the case has a filter or a run mask:
it reads the acting cells and gives the cells outside them the BGK collide
(`learned/corbetta.py:271-284`). So it does not accept a data normalization either.

**The whole change** is one class attribute and one argument:

```python
# solver/lbm/collisions/common/base_collision.py
class BaseCollision:
    accepts_data_normalization: ClassVar[bool] = False
    """
    Whether the bracket of the collision also applies its data normalization.

    False for every collision that computes physics on the carrier: a mask, a filter, a
    relaxation or an entropy read on normalized values is wrong without an error. A
    collision that a network computes whole, and that reads nothing else, may set it.
    """

    @contextmanager
    def normalized(self, fields, *, is_normalized):
        if is_normalized:
            yield
            return
        applied = self.normalize_units_data(
            fields, data=self.accepts_data_normalization
        )  # the gate
        try:
            yield
        finally:
            self.denormalize_units_data(
                fields, applied
            )  # undoes only what `applied` records
```

- **The numbers of every collision stay bit for bit,** because the boolean is `False`
  everywhere and `data=False` is the units-only path that `normalize` has today (where
  the argument is called `feature`).
- **"Not twice" is in `unit_normalize` and `data_normalize`,** which read the tags of the
  carrier: for the units, as today, and now for the data too
  ([What `Normalize` becomes](#what-normalize-becomes)).
- **No config key is added now** (answer 23). `BaseCollision` goes on building `Normalize`
  with the default, `none` (`base_collision.py:135`). The key arrives on the config of
  the first collision that accepts a data normalization, and on that config only.

**What the first collision that sets the boolean must add.** It is listed here so that it
is not found by accident. None of it is built now.

1. A `data_normalization` key on its config, passed to `Normalize`.
2. The run path. In a run the bracket returns early (`is_normalized=True`), so the data
   normalization would not be applied in a rollout.
3. A rule for what its network writes. `F_collided` is created inside the bracket, so
   `data_denormalize` does not know it and would leave it normalized.
4. A fit, if its scheme needs one. The pre-pass reaches only a collision that trains
   alone (`fitting.py:69-78`).

**A known gap.** The tag holds the type of a scheme, not its statistics, and a collision
that does not accept a data normalization does not check the tag. Under a solver that
normalized the carrier during a step, such a collision would compute physics on
normalized values. An LBM solver with `data_normalization: {type: batch}` does that, on `main`
too: the rollout entry converts units only, but each step normalizes the data. The maintainer
chose to leave it ([What the build changed](#what-the-build-changed)).

### Files

```text
neurde/normalization/
  normalize.py       Normalize; excluded() and is_normalizable() move in      changed
  scheme.py          the two base classes, the registry, normalization_class, new
                     and the `none` scheme
  batch.py           BatchStandardization                                     from feature.py
  mean_center_std.py        MeanCenterStd                                            new
  robust_asinh.py    RobustAsinh                                              from front_end.py
  plugins.py         imports the scheme files                                 new (as collisions/plugins.py)
  robust.py          Reservoir, robust statistics                             unchanged
  units_norm.py, offsets.py                                                   unchanged
neurde/utils/ml/layers.py                          interval_width, bound_to_interval added
neurde/config/common/normalization.py              the config base, NORMALIZATION_CONFIGS, the four scheme configs
neurde/config/collisions/common/base_collision.py  LearnedScaleCollision: its fields (with denormalize_output) and INTERFACE_EXEMPT
neurde/config/collisions/learned_relaxation_rate/learned_relaxation_rate.py   feature_normalization (default none); its two INTERFACE_EXEMPT entries go
neurde/config/run_models.py                        the run key `data_normalization` (line 90)
neurde/runtime/run_checks.py                       the compose check of the schemes
neurde/training/fitting.py                         the pre-pass above
neurde/solver/base/learned.py                      needs_fit deleted
neurde/solver/lbm/collisions/common/learned_collision.py   replaces learned_scale.py
neurde/solver/lbm/collisions/learned/learned_collisions.py LearnedCollisionBase -> FullyLearned
neurde/solver/lbm/collisions/entropic/entropic.py, kbc/kbc.py        the learned type bases
neurde/solver/lbm/collisions/entropic/learned/entropy_root_core.py   unbound_scale, warm_start_state
neurde/fields/carrier.py                           the keyword and attribute `normalization_type` -> `data_normalization`
neurde/runtime/distributed/ddp.py                  RUNNING_STAT_PREFIXES -> RUNNING_STAT_NAMES; batch.py imports it
neurde/checkpoints/simulation.py, neurde/simulation/lifecycle.py   the record of the run's data normalization
neurde/solver/base/solver.py, neurde/solver/surrogate/solver.py    the constructor arguments; the two `"batch"` tests
neurde/solver/base/rollout.py (160), neurde/solver/base/kinetic_solver.py (516)   `feature=False` -> `data=False`
neurde/solver/lbm/forcing/build.py                 the refusal at line 284
neurde/api/config.py (22, 64), neurde/api/collisions.py (129, 168)   the public names FrontEndConfig and LearnedCollisionBase
```

On `main`, 89 tracked files outside `docs/notes` hold a name that this plan removes: 45 in
`neurde`, 31 in `tests`, 11 in `docs`, one each in `configs` and `models`. The count is
that of `git grep -l -E` with this pattern, which the build reuses step by step. The rename of answer 22 adds the callers of
`normalize` and `denormalize`: about 40 calls in 9 files of `neurde` and `tests`
(pattern `\.(normalize|denormalize)\(`), some of which the count already holds.

```text
LearnedScale\b|ScaleChart|learned_scale\b|per_cell_scale|FeatureFrontEnd|FrontEndConfig|front_end|
NormalizationType|normalization_type|channel_dependent|feature_transform|feature_inverse|
FeaturePolicyMismatchError|LearnedCollisionBase|AppliedNorms\.feature|applied\.feature|feature=False|feature=True
```

### Renames and what each decides

There is no translation of old names (answer 4).

| Today                                                                                   | After                                                                                              |
| --------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------- |
| `Normalize(normalization_type=, channel_dependent=)`                                    | `Normalize(data_normalization=<config>)`, `none` by default. Solvers drop `channel_dependent` too. |
| `normalize(fields)`, `denormalize(fields, applied)`                                     | `normalize_units_data(fields)`, `denormalize_units_data(fields, applied)` (answer 22)              |
| `normalize(fields, feature=False)`                                                      | `normalize_units_data(fields, data=False)`                                                         |
| The unit loops inside `normalize` and `denormalize`                                     | `unit_normalize`, `unit_denormalize`                                                               |
| `feature_transform`, `feature_inverse`                                                  | `data_normalize`, `data_denormalize`                                                               |
| `AppliedNorms.feature` (partitions)                                                     | `AppliedNorms.data` (variables)                                                                    |
| `FeaturePolicyMismatchError`                                                            | `DataNormalizationMismatchError`, raised by the same load hook                                     |
| `fields.normalization_type`, `Fields.build(normalization_type=)`                        | `fields.data_normalization`, `Fields.build(data_normalization=)`. It is public API.                |
| run key `normalization: batch`, `normalization: none`                                   | `data_normalization: {type: batch}`, `data_normalization: {type: none}` (the default)              |
| `solver.normalization_type == "batch"` (`solver.py:1233, 1311`, `forcing/build.py:284`) | `solver.has_data_normalization`, whatever the type                                                 |
| `units_signature["normalization_type"]` of a simulation checkpoint                      | the `type` of the run's data normalization (`"none"` when it is off)                               |
| collision key `front_end:`                                                              | `feature_normalization:`, with `fit_batches` and `cells_per_batch` beside it                       |
| `front_end: {transform: none}`                                                          | `feature_normalization: {type: none}`                                                              |
| `RUNNING_STAT_PREFIXES` (`_bn_running_mean_<variable>`)                                 | `RUNNING_STAT_NAMES` (`data_running_mean`, `data_running_std`, one pair in each variable's scheme) |
| `INTERFACE_EXEMPT`: `front_end.fit_batches`, `front_end.cells_per_batch`                | `fit_batches`, `cells_per_batch`                                                                   |
| `FeatureFrontEnd`, `self.front_end(x)`                                                  | `RobustAsinh`, `self.feature_normalize(x)`                                                         |
| state keys `front_end.*`, `chart.*`                                                     | `feature_norm.*` (with `output_scale`)                                                             |
| `ScaleChart`, `self.chart(y)`, `self.chart.state(alpha)`                                | `self.feature_denormalize(y)` then `bound_to_interval`; `warm_start_state(...)`                    |
| `LearnedScale`                                                                          | `LearnedCollision`. `LearnedEntropicBGK` and `LearnedKBC` keep their names.                        |
| `LearnedCollisionBase`                                                                  | `FullyLearned`                                                                                     |

## Order of work

After each step the tests are green, and the numbers of every collision equal the
baseline of step 0 bit for bit. Each step updates the YAML files, the test fixtures, the
public API snapshot and the documentation that its own renames touch, in the same step.

0. **The baseline.** The harness named in the second revision (`main_compare.py`) covers
   the numeric collisions and the entropic MLP only, with no fitted model and no
   gradient. Before any change, store the outputs and the parameter gradients of all 12
   learned methods at `616bad8`, the head of `main`: fitted and unfitted, in float32 and
   float64, and under mixed precision where the method supports it.
   - _It must be deterministic._ Set the seed before each model is built and before each
     forward, fix the number of threads, and run one forward before the stored one. `ViT`
     has dropout of 0.1 and makes its positional embedding from the global random state
     at its first forward (`vit.py:67, 70, 254-265`). The second review compared `main`
     with itself: 1280 values differ without a seed, and none with one (finding 11).
   - _Where it starts._ The second review's script `models12.py` already does this on
     CPU. The other plan describes a baseline of the same kind in its section "The gate".
     The two plans should share one.
1. **The schemes.** The base classes, the registries, the configs in the config layer,
   and `none`, `batch`, `mean_center_std` and `robust_asinh`, each with its tests. Nothing uses
   them yet. `NormalizationType` and `FrontEndConfig` stay until the step that removes
   their last user (steps 2 and 3).
2. **The data normalization of a solver, and the boolean.** `Normalize` consumes the
   `batch` scheme and reads the data tag. The renames of "feature" to "data" happen here,
   with `carrier.py`, `ddp.py`, the simulation checkpoints and the run key.
   `accepts_data_normalization` and the `data=` argument in the bracket of a collision go
   in with it.
3. **The feature normalization, the fit and the chart, in one step.** `LearnedCollision`,
   `FullyLearned`, `run_per_cell`, the two functions in `utils/ml/layers.py`, the two
   members in each type base, the calls in each model and the DEQ functions.
   `LearnedComponent.needs_fit` is deleted. `fitting.py` uses the hook. `ScaleChart`,
   `LearnedScale` and `learned_scale.py` are deleted. The collision configs and
   `models/entropic_paper_entropy_root_deq.yaml` change here.
   - _Why one step._ The fourth revision had two. The chart is fitted only by
     `LearnedScale.observe` and `fit` (`learned_scale.py:314-316, 330-331`) and is applied
     inside `per_cell_scale` (`:269-298`). A step that moves the fit and replaces
     `per_cell_scale` while the chart still exists leaves nothing that fits the chart, so
     a fitted model would change its numbers between the two (finding 7).
4. **A section "write your own normalization"** in the plugin guide.

## Tests

The schemes:

- Each scheme: `denormalize(normalize(x))` returns `x` to rounding, a fit on known
  statistics, and a state dict loaded into a fresh object with its fitted flags.
- A side that is fitted keeps its statistics when the other side is fitted
  (`tests/training/test_fitting.py:132` today, finding 1).
- An unfitted `robust_asinh`: its input side returns its argument in both directions, and
  its output side applies the formula with the scale 1 (findings 2 and 14).
- `mean_center_std` on a constant channel, on a channel with one infinite cell and on a channel
  with no finite cell (finding 10).
- `denormalize` of a float32 tensor on an object with float64 statistics returns float64,
  with the gradient of today's chart (finding 12).
- With `denormalizes=False`, every registered scheme that can hold an output side returns
  the argument of `denormalize` in the physics dtype, and holds and fits no output side
  (answer 20).
- `mean_center_std` with an output side: `denormalize` of a fitted object returns
  `z * std + mean` with the statistics of the target (answer 18).
- The one object against stored values of today's front end and chart, forward and
  backward, bitwise (the second review's `one_object.py` becomes the test).

The registry and the configs:

- An unknown name gives the message that lists the registered names, and a scheme defined
  in a plugin is found.
- Each refusal, with its message: a scheme without `denormalize` as a data normalization,
  `batch` on a model that denormalizes its output, a scheme that fits on a solver, and
  `null` for either key (finding 5).
- Every YAML file in `models/` builds.

`Normalize`:

- `normalize_units_data` gives the carrier that `unit_normalize` followed by
  `data_normalize` gives, and `denormalize_units_data` restores it. With `data=False` it
  gives the carrier of `unit_normalize` alone.
- `feature_normalize` and `feature_denormalize` return what the scheme object in
  `self.feature_norm` returns.
- Two nested brackets under `batch` normalize once and restore the carrier (finding 8). A
  carrier that another scheme normalized is refused.
- A first call in evaluation mode records no running statistics (finding 9).
- The broadcast of the running statistics of `batch` across ranks finds its buffers, and
  does not find those of a PyTorch `BatchNorm` layer (finding 6).

The learned collisions:

- Bounding the denormalized `warm_start_state(alpha)` returns `alpha`, for a fitted and
  for an unfitted model, so that `bound_to_interval` and `unbound_scale`, which are in two
  files, stay inverses (finding 2).
- `bound_to_interval` stays inside the shipped interval `[1, 3]` for every finite input,
  in float32 and float64. It is not tested on other intervals: with `[1.9, 2.1]` it
  leaves the interval by `1.5e-9`, a defect of `main` that this plan keeps
  ([Found while reading](#found-while-reading-not-part-of-this-design), finding 18).
- A learned entropic and a learned KBC model with the same interval and the same fitted
  scale give the same scale for the same network output, so that the two copies of the
  glue do not drift.
- The pre-pass: a dataset without a teacher scale is read once, and the log names the side
  that observed nothing. The pre-pass of `deq` on data with a teacher scale fits its
  features and raises nothing (finding 3). A `tau_net` is still refused for
  `train_collision`, and inside a solver it gives no warning with its default config
  (finding 15).
- One model compiled with `torch.compile` gives the numbers of its eager run to the
  tolerance that `main` has between the two.
- For the boolean: every registered collision has `accepts_data_normalization` at `False`.
  A test collision that sets it, built with `batch`, has its carrier normalized inside the
  bracket and restored after it. The same test collision with the boolean at `False` has
  its carrier untouched.

## Open questions

No design question is open. One reading and one placement await the maintainer's
confirmation.

**1. The reading of answer 19.** The maintainer wrote: "only use the feature normalization
if the current code uses it." The plan reads it as: no collision method gains a call that
it does not have today.

| Methods                                                                      | Today                                       | After                                         |
| ---------------------------------------------------------------------------- | ------------------------------------------- | --------------------------------------------- |
| `MLP`, `CNN`, `UNet`, `Swin`, `ViT`, `EntropyRootDEQ`, `NativeDEQ`, `KBCMLP` | `self.front_end(...)` and `self.chart(...)` | `feature_normalize` and `feature_denormalize` |
| `DEQ`, `PaperEntropyRootDEQ`, `TauNet`                                       | `self.front_end(...)` only                  | `feature_normalize` only                      |
| `Corbetta`, and every numeric collision                                      | Neither                                     | Neither                                       |

This table is about the feature normalization only. The data normalization is separate:
every collision calls it and its denormalization in the bracket of its `forward`, behind
the boolean `accepts_data_normalization`
([The data normalization of a collision](#the-data-normalization-of-a-collision)).

The plan already did this, so the reading changes nothing. It bears on one default. The
tau net calls its front end today, and nothing can fit that front end, so its features
pass through unchanged. The plan gives its config the default `{type: none}`, which keeps
the call and the numbers and gives no warning. If answer 19 means something else, this
section is where it is corrected.

**2. Where the functions of the fit go** (answer 24). The maintainer said that they do not
belong in `LearnedCollision`, and did not name the place. The plan puts the building of
the two tensors in the pre-pass (`training/fitting.py`), and the entry points
`feature_observe` and `feature_fit` on `Normalize`
([What `Normalize` becomes](#what-normalize-becomes)). Answer 25 settles the one function
that had stayed in the collisions, `output_target`: the pre-pass computes it.

## What does not change

- The unit normalization, `units_norm.py` and `offsets.py`.
- The arithmetic of the batch method, of the front end and of the chart.
- The numbers of an unfitted model: its features pass through, and its scale is computed
  with a normalization scale of 1.
- The rule that a learned collision inside a solver has no pre-pass and is pretrained
  alone, and the check of which collisions train alone (`run_models.py:424, 428`).
- `LearnedEquilibrium.arm_network`, which keeps its renormalization in the physics dtype
  and stays an override of its own.

## What changes on purpose

These behaviours differ from `main`. Each is stated where it arises.

- A second `normalize_units_data` call on a carrier that is already data-normalized no longer
  normalizes again ([What `Normalize` becomes](#what-normalize-becomes)).
- `paper_entropy_root_deq` runs no pre-pass, so a training run of it draws different
  random numbers ([The pre-pass](#the-pre-pass)).
- The combination "input transform off, chart fitted" is gone
  ([`LearnedScale` is deleted](#learnedscale-is-deleted)).
- The buffers of the running statistics and the state keys of the learned collisions
  have new names, and old checkpoints do not load (answer 4).

The review of the build found two more, both in the `batch` scheme:

- Per-channel statistics that are loaded into a fresh model with one scalar for each
  variable are refused. `main` adopted them.
- A second `denormalize` with no `normalize` left to undo raises an error. `main` left the
  carrier normalized.

## Out of scope

- **The feature normalization of the learned equilibrium closures.** They build features
  with the same `InputSpec` and have no front end today. `build_feature_norm`
  is on `Normalize`, so a closure can take one later with a config key and one call.
- **The surrogates' own centres and scales** (`surrogate/network.py:168-178`). They are
  set from the case and are not fitted.
- **A fitted data normalization on a solver.** It needs a pre-pass for a solver.
- **A collision that accepts a data normalization.** The boolean is built, and what the
  first such collision must add is listed in
  [its section](#the-data-normalization-of-a-collision).
- **The defect that a full LBM rollout does not work under `batch`**
  ([batch_normalization_full_rollout.md](../issues/batch_normalization_full_rollout.md)).
  The first review adds one fact to that note: under `batch`, a float `fluid_mask` is
  normalized too.
- **The transforms with no statistics inside the DEQ models** (`symlog` of the hints with
  hand-set gains, `tanh` of the latent state).

## Found while reading (not part of this design)

- **The widths of the chart are float32 in a float64 run.** `torch.where` with two Python
  floats returns the default dtype (`learned_scale.py:136`). With the interval
  `[1.9, 2.1]` the scale then leaves the interval by `1.5e-9`. With `[1, 3]`, which the
  shipped configs use, it does not. The plan keeps this, because fixing it changes
  numbers. It needs a decision of its own.
- **The front end of the tau net is never fitted.** `LearnedRelaxationRate` cannot train
  alone, and a collision inside a solver has no pre-pass. The plan now makes its config
  say so (default `none`). Giving it a fit is not part of this design.
- **`arm_network` rounds the fitted statistics** to float32 and back under mixed
  precision. The plan kept that, for the same reason. The build now fixes it
  ([What the build changed](#what-the-build-changed)).
- **Training on several simulations shares parameters, not buffers.**
  `CaseModels.share_weights` checks that a member holds no parameter of its own
  (`training/case_models.py:60-95`). The fit variables of a `feature_norm` are buffers.
  Today it shares learned closures only, which have no feature normalization. When it
  comes to share a learned collision, the fit variables must be shared too.
- **`ComponentCheckpoints` is also built by hand** in the surrogate solver and in the
  learned equilibrium (`surrogate/solver.py:270`, `equilibrium.py:120`).

## What the reviews changed

### The first review (third revision)

| Finding | What the review said                                                              | What this revision does                                                                                                 |
| ------- | --------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------- |
| 1 to 5  | In-place data normalization corrupts a collision silently                         | Only a class that sets `accepts_data_normalization` takes one, and none does (answers 9, 10).                           |
| 2       | "The logarithm gives `nan`" is false: `entropy_h` clamps, so the error is silent  | The sentence is gone. The measured table takes its place.                                                               |
| 6       | The scheme configs were in a layer the config layer may not import                | The configs are in `neurde/config`. The lookup copies `filter_class`.                                                   |
| 7       | `LearnedComponent.needs_fit` hides the new property                               | It is deleted, in step 3.                                                                                               |
| 8       | `observe` could not be written, `fit_batches` was undefined, a double read        | The pre-pass written out (it builds the tensors itself since answer 24), and the pre-pass settings on the model config. |
| 9       | The slots accepted schemes that cannot work there                                 | The output slot is gone, so the cases are gone.                                                                         |
| 10      | Deleting `LearnedScaleCollision` breaks the check of which collisions train alone | The config class stays. `Corbetta`'s config gains no key.                                                               |
| 11      | The named harness does not cover the change                                       | Step 0 stores a baseline of all 12 learned methods.                                                                     |
| 12      | The tag cannot tell statistics apart, and an error leaves the carrier half done   | Stated as a known gap. No collision of today applies a data normalization.                                              |
| 13      | The output slot is scope creep                                                    | Dropped. The model's one `feature_norm` holds the output side (answer 13).                                              |
| 14      | `alpha_of`, `gamma_of` and the validator were written twice                       | One `scale_bounds`, one validator, one `interval_width`. Each model calls the two lines (answer 12).                    |
| 15      | `LearnedCollision` is vague beyond the constructor, and its name clashes          | `run_per_cell` is a function. `LearnedCollisionBase` is renamed (answer 8).                                             |
| 16      | Schemes "made when first seen" lose the load hook and the rank broadcast          | A collision builds its schemes in the constructor. A solver keeps the hook. `ddp.py` is listed.                         |
| 17      | `batch.denormalize` undoes only the most recent call                              | Stated as a limit, as today. A collision restores by putting the tensors back.                                          |
| 18      | One `arm_network` for every learned model is not right                            | It is one for the learned collisions. `LearnedEquilibrium` keeps its own.                                               |
| 19      | Closures and surrogates were not addressed                                        | Stated as out of scope, and the summary no longer claims more.                                                          |
| 20      | The two plans conflict                                                            | Answer 7, with what the other plan must rewrite.                                                                        |
| 21      | "After each step the tests are green" was false                                   | Each step now updates its own YAML, fixtures, snapshot and docs.                                                        |
| 22      | The file list and the rename table were incomplete                                | Both are extended, with the decision for each file.                                                                     |
| 23      | "The same 15 lines, three times" was wrong                                        | Corrected in the table of what exists today.                                                                            |
| 24      | One test was named                                                                | The section "Tests".                                                                                                    |

Where I did not follow the first review: it advised keeping the bound and its inverse in
one file. Your answer 2 puts the inverse with the DEQ code, so they are in two files, and
they share the one `interval_width`.

### The second review (this revision)

The review judged the one-object design sound and the text around it not fit to build
from. I checked its claims about `main` against the code before changing the plan: the
frozen fit, the chart's cast and inverse, the unread data tag, the matching of buffer
names in `ddp.py`, the layer order, the 12 call sites and the files it found missing all
hold.

| Finding | What the review said                                                                   | What this revision does                                                                                                                                     |
| ------- | -------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 1       | The fit overwrites statistics that are already fitted                                  | `observe` skips a fitted side. Stated, with today's test.                                                                                                   |
| 2       | The unfitted output had two readings, and one moves two DEQ warm starts                | The output side always applies its formula. Written in the pseudocode and tested.                                                                           |
| 3       | Three signatures of the fit, and `deq` is handed a target it cannot hold               | One signature, with the base class calling `fit_statistics` once for each side. The pre-pass asks for a target only with an output side.                    |
| 4       | Only `robust_asinh` was accepted on 8 of 11 methods                                    | `mean_center_std` and `none` are accepted too, and the denormalization can be switched off (answers 18 and 20).                                             |
| 5       | `null` and `none` contradicted each other, and the refusals had no mechanism           | `{type: none}` is the one way to switch off, with a config class. `separate_output` and `normalization_class` hold the refusals. `run_checks.py` is listed. |
| 6       | `ddp.py` may not import from `batch.py`                                                | The constant stays in `ddp.py`, and `batch.py` imports it. The names avoid those of `BatchNorm`.                                                            |
| 7       | Steps 3 and 4 cannot be separated                                                      | They are one step. Step 1 says that the old config classes stay until their last user goes.                                                                 |
| 8       | "Not normalized twice" was not implemented                                             | `data_normalize` reads the data tag. Written in the pseudocode and tested.                                                                                  |
| 9       | A `batch` scheme made at the first call starts in training mode                        | It is created with `.train(self.training)`, and tested.                                                                                                     |
| 10      | `mean_center_std` had no guard for constant or non-finite channels                     | It follows the rules of `robust.py`.                                                                                                                        |
| 11      | The baseline fails on the ViT without a seed                                           | Step 0 states the seed, the threads and the first forward.                                                                                                  |
| 12      | The cast, the denormalization and the bound are written 12 times                       | The cast is inside `denormalize`. The count is corrected. No helper is added, which is my call.                                                             |
| 13      | The two type bases hold the same two members                                           | Kept (answers 11 and 16), with a test.                                                                                                                      |
| 14      | `denormalize` does not undo `normalize` while unfitted                                 | With one side, `denormalize` passes through until the fit.                                                                                                  |
| 15      | The tau net starts to give a warning that cannot be followed                           | Its config defaults to `none`, and the warning names pretraining only where it is possible.                                                                 |
| 16      | "The random numbers after the pre-pass are those of `main`" is false for the paper DEQ | Stated as an accepted difference.                                                                                                                           |
| 17      | `RobustAsinhConfig.center` has no user                                                 | Deleted.                                                                                                                                                    |
| 18      | A planned test fails on an interval that the config accepts                            | The test uses the shipped interval.                                                                                                                         |
| 19      | The list of files is incomplete                                                        | Extended. The count is 89, with the search pattern recorded.                                                                                                |
| 20      | Small gaps in the pseudocode                                                           | A fitted flag only for a scheme that fits; the `getattr` explained; the key of the `ModuleDict`; the name `output_channels`.                                |
| 21      | Tests that the plan should name                                                        | Added to "Tests".                                                                                                                                           |

The stale passages that the review listed are corrected.

## Confidence

- **Sure:** the description of the code today. The two reviews checked the counts (10 and
  11 call sites, the two callers of the inverse), the commit, and that the data tag is
  never read. I checked the second review's claims about `main` against the code.
- **Measured by the second review, on CPU, with its own prototype of the pseudocode:** the
  one object gives the numbers of `main` in every bit, for the arithmetic and for all 12
  learned methods, fitted and unfitted. The object's state dict restores its flags. The
  compiled tensor code of the one object equals that of `main`.
- **Measured by the first review, on CPU:** the numbers of a collision under in-place data
  normalization are wrong and finite. A `mean_center_std` data normalization before
  `robust_asinh` changes nothing.
- **Checked by me against the code:** the layering rule, `run_models.py:424, 428`, the
  clamp in `entropy_h`, the hidden `needs_fit`, how `ddp.py` matches buffer names, the
  frozen-fit rule, the cast inside the chart, and the count of 89 files.
- **Not measured by anyone:** a GPU, real mixed precision, more than one rank, a compiled
  step of a whole model, a long training run, and the order of work itself.
- **Written after the second review and not prototyped:** the output side of
  `mean_center_std`, the switch `denormalize_output`, the
  `none` scheme on a model with an output side, the check of the data tag, the new buffer
  names, and the tau net's default. The prototype of the second review predates them. Its
  measurements cover `robust_asinh`, which is the only scheme that the shipped models use.
- **Not built:** the boolean and its gate. Neither review nor I ran them.
- **Read by me, not measured:** that `Corbetta` reads the mask and computes a BGK collide
  inside its forward, and that it cannot train alone. That an unfitted front end of the
  tau net passes its features through, so that the default `none` keeps its numbers.
- **Unsure:** whether the step 0 baseline under mixed precision needs a GPU to mean
  anything, and my reading of answer 19.
- **Mine, not from a source:** the reading of the chart as a bound composed with the
  inverse of `robust_asinh`, the `output_channels` argument, the `separate_output`
  attribute, the `output_target` hook, the key `denormalize_output` beside the block, the
  verb form of the six function names, and the
  `robust_clip` example, and the placement of the fit after answer 24.

## Connections

- The fitted half of the chart is what machine learning calls target normalization: the
  network predicts a normalized target, and the prediction is denormalized.
- The equilibrium closures already register their renormalizations by name
  (`register_equilibrium_renormalization`). Those enforce positivity and conservation
  and are not normalizations in the sense of this note, but the pattern is the same.

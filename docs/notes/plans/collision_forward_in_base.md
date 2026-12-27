---
kind: plan
area: models
status: proposed
opened: 2026-12-24
---

# One `forward` in `BaseCollision`, one `collide` per collision type, after the two routes of a filter

**Status:** draft, third revision (2026-12-26). Nothing is built. The plan is written to
be executed in one build, in this order: the plan
[collision_gather_route.md](collision_gather_route.md) first (Part A), then the
reorganization of `BaseCollision` (Part B). The decisions that are still open are in
[Decisions for the maintainer](#decisions-for-the-maintainer). Each task names the
decisions that block it.

**Replaces** the second revision, which was written against commit `5cbe891` and is kept
at `/pscratch/sd/k/khegazy/neurde/gate/collision_forward_plan_evidence/collision_forward_in_base_rev2.md`.
The review of the first revision is at
`/pscratch/sd/k/khegazy/neurde/gate/collision_forward_plan_review_1.md`. The scripts of
every measurement that this note cites are in
`/pscratch/sd/k/khegazy/neurde/gate/collision_forward_plan_evidence/`.

**Goal:** Every collision runs the same sequence of steps, written once in
`BaseCollision.forward`. A collision type writes only `collide`, the part that is its
own. A config field chooses whether a filtered collision gathers its acting cells. The
two learned type bases that have no body, and the classmethod `scoped_variables`, are
deleted.

**Code level:** research-grade (kept and shared code). The code blocks are sketches of
the organization, not finished bodies.

**Starts from:** `main` at `63379bd` (pull request 11, the normalization schemes).
**Line numbers** are those of that commit. Paths without a prefix are under
`neurde/solver/lbm/collisions/`.

## What changed since the second revision

| What changed on `main` or in the instructions                                                                                                   | What it does to this plan                                                                                                                                         |
| ----------------------------------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `LearnedScale`, the front end and the chart are gone. `Normalize` holds `feature_normalize`, `feature_denormalize` and the fit.                 | The search for a front end, the export of `LearnedScale` and the question of what "denormalize the data normalization" means (old D7, D11) are closed.           |
| Each learned method calls `feature_normalize` and `feature_denormalize` itself. The maintainer decided this (answer 17 of the normalization plan). | The base builds the raw features and evaluates the filter. It does not normalize the features.                                                                    |
| `BaseCollision.normalized` applies the units and, on a class that sets `accepts_data_normalization`, the data normalization. No class sets it.  | Steps 1, 3 and 8 of the request exist in one bracket. Step 2, `cure_input`, has to be placed inside it (D18).                                                     |
| `LearnedCollision` holds the one constructor of the learned collisions.                                                                          | The ten repeated lines (old D9) are gone.                                                                                                                         |
| `LearnedEntropicBGK` and `LearnedKBC` are empty again (answers 25 and 26 removed their members).                                                 | Task B1 deletes them. Their methods inherit `LearnedCollision` and their type directly, as the request of 2026-12-24 asked.                                       |
| The class flag `gathers_acting` chooses whether a class gathers (pull request 7).                                                                | [collision_gather_route.md](collision_gather_route.md) turns it into a config field. That plan is Part A here, with the amendments of [its review](#review-of-the-gather-route-plan). |
| The maintainer, 2026-12-26: the gather-route plan is executed first, together with this reorganization.                                          | One build, one branch, one gate. The order of the two plans (old D1, D15) is closed.                                                                              |
| The stored baseline was captured at `5cbe891` with calls that no longer exist (`observe`, `fit`).                                                | Task 0 ports the harness and captures a new baseline at `63379bd`. No number of the old baseline is a result about today's code.                                 |

## Summary

- **Part A, the two routes.** A config field `evaluate_on_filtered` replaces the class
  flag `gathers_acting`. Route 1 computes every cell and keeps the acting cells. Route 2
  gathers the acting cells and computes them alone. The design is that of
  [collision_gather_route.md](collision_gather_route.md). Its review found one step that
  cannot work as written and five smaller points
  ([the review](#review-of-the-gather-route-plan)).
- **Part B, the sequence.** Six classes write a `forward` today (`BGK`, `MRT`,
  `EntropicBGK`, `KBC`, `LearnedRelaxationRate`, `Corbetta`). Each is replaced by a
  `collide`. One `forward`, in `BaseCollision`, holds the steps they share.
- **What is deleted.** `LearnedEntropicBGK`, `LearnedKBC` and
  `BaseCollision.scoped_variables`. All three are public names, so this is a breaking
  change. So are the new keywords of the hook `entropic_scale`.
- **What does not change.** Part B changes no forward value of any working call. Part A
  changes two collisions on purpose, to roundoff: the filtered entropic MLP and
  Corbetta compute every cell by default.
- **What is not measured on today's code.** Whether Part B moves the gradients of the
  learned KBC at rounding level, as it did on the older code (D3). Task 0 builds the
  gate that sees it.
- **Who writes what (decided, answer 10).** The base of each collision type writes
  `collide`, and `BaseCollision.forward` calls it. A method writes the function of its
  type, such as `entropic_scale`.
- **Where the plan departs from the words of the request.** The base does not gather:
  each method does, as the gather-route plan fixes. The measuring bracket is a step
  that the request does not name.

## What the maintainer said

The request of 2026-12-24:

1. "The collision forward will live in BaseCollision, it will do the following in this
   order: unit normalize input, cure_inputs, data normalize inputs, build features,
   calculate filter, call method/type "collide" function, repair outputs, denormalize
   the data normalization followed by the unit normalization."
2. "This means that each method/type combination will be writing the new "collide"
   function."
3. "You should double check that this order will not change the order of how commands
   are currently called in all of the collisions. That is, this reorganization should
   produce the same results bit for bit."
4. "After moving the filter capabilities to the BaseCollision class, the
   LearnedTypeBase classes no longer have any functions and should be removed.
   Therefore, the learned methods will need to inherit the classes that were previosly
   inherited through the base class."
5. "Consider the issues in docs/notes/plans/backlog.md (on the collisions_reorganization
   branch)".

On 2026-12-26:

6. "Add removing scoped_variables to the collision forward plan".
7. "The normalization now holds components that previosly existed in the collisions".
8. "The treatment of the filter has changed. Review
   docs/notes/plans/collision_gather_route.md and also update the plan because you will
   first execute this plan along with the BaseCollision reorganization."
9. "Some of the learned collision type base classes do not have anything in them."

**How the plan author reads 8 and 9.** "The plan" to update is this note. "This plan"
to execute first is the gather-route plan, in the same build as the reorganization. The
classes of 9 are `LearnedEntropicBGK` and `LearnedKBC`, which hold a docstring only.
`FullyLearned` holds two class attributes and no function (D19).

The answers of 2026-12-26 to the four decisions that blocked the build:

10. On who writes `collide` (D2): "the collide type base class should holde the
    collide function, which is called by the collision base class. The method
    realizations will hold the type specific functions that are being replaced (e.g.
    entropic_scale for entropic)." The plan author reads "the type specific functions"
    as the hooks `entropic_scale` and `predict_rate`, which each method overrides.
11. On the branch and the GPU (D10): "For github you will run on your own github
    branch, you can pick that name. You can submit jobs to the debug queue."
12. On where Corbetta refuses `evaluate_on_filtered: true` (D21): "In __init__".
13. On the open question of the gather-route plan, whether the zero input of the two
    MLPs and the limiter also goes: "leave this as an issue. I'm not sure if the
    limiter case is for DUGKs or not. This will be revisited."

**Decisions recorded in other notes that bind this plan.**

- [normalization_schemes.md](normalization_schemes.md), answer 17: "The feature
  normalization and denormalization calls should happen inside the collision method,
  which is a realization of a collision type."
- The same note, answers 9, 10 and 23: a data normalization is for a collision that a
  network computes whole, `accepts_data_normalization` gates it, and no collision
  accepts one today.
- [collision_gather_route.md](collision_gather_route.md), answers 1 to 8: the two
  routes, the name `evaluate_on_filtered`, Newton's statistics and Corbetta.
- Two accepted differences from the older `main` are already in `63379bd`: the
  relaxation written `F + (Feq - F) / tau`, and the values of solid cells.

## Terms

- **Type and method.** A collision type is a family that shares the relaxation (`BGK`,
  `MRT`, `EntropicBGK`, `KBC`, `LearnedRelaxationRate`, `FullyLearned`). A method is one
  way to compute what the type needs, such as the entropic scale. The registry holds 18
  `(type, method)` pairs.
- **Hook.** The function that a method writes for its type: `entropic_scale` (12
  entropic methods and 2 KBC methods) or `predict_rate` (1 method).
- **Acting cells.** The cells inside the filter, inside the run mask `fluid_mask`, and
  that the method can compute (`method_filter`). `acting_cells` returns a boolean tensor
  of shape `(batch, 1, *grid)`, or `None` when every cell acts.
- **Route 1 and route 2.** Route 1 computes every cell and keeps the acting cells.
  Route 2 gathers the acting cells into a tensor of shape `(1, C, n, 1, ...)`, computes
  them alone, and scatters the result back.
- **Measuring bracket.** `BaseCollision.measuring`. Inside it the carrier holds the
  equilibrium of the moments of the populations (the state equilibrium) in place of
  `Feq`, and a collision called alone gets its `time_scale` from the recorded viscous
  time.
- **Unit bracket.** `BaseCollision.normalized`. Inside it the carrier is in the
  solver's units.
- **Gate.** The harness that captures every output of every collision before a change
  and compares it after.

## What exists on `main`

### Six forwards

| Type (file)                                                                  | Unit bracket | Measuring bracket                                    | Features and filter                                                     | Hook                               |
| ---------------------------------------------------------------------------- | ------------ | ---------------------------------------------------- | ----------------------------------------------------------------------- | ---------------------------------- |
| `BGK` (`bgk/bgk.py:38`)                                                      | yes          | no                                                   | none                                                                    | none                               |
| `MRT` (`mrt/mrt.py:172`)                                                     | yes          | no                                                   | `acting_cells`, unless `sigma` is set (`:216`)                          | none                               |
| `EntropicBGK` (`entropic/entropic.py:159`)                                   | yes          | yes, with the state equilibrium (`:202`)             | inside each method                                                      | `entropic_scale(fields)`           |
| `KBC` (`kbc/kbc.py:330`)                                                     | yes          | yes, with the `Feq` of the carrier (`:383`, `:406`)  | inside each method, after the split of the departure                    | `entropic_scale(fields)`           |
| `LearnedRelaxationRate` (`learned_relaxation_rate/learned_relaxation_rate.py:113`) | yes    | yes, with the `Feq` of the carrier (`:137`)          | in the type's `forward`, with `feature_normalize` (`:140-142`)          | `predict_rate(fields, *, features)` |
| `Corbetta` (`learned/corbetta.py:244`)                                       | yes          | no                                                   | `acting_cells` (`:272`)                                                 | none                               |

- **The measuring call of the entropic type.** `EntropicBGK.forward` measures the scale
  only when `dist_label` is `None` or the mass population (`:196`). It reads
  `method_filter` after the scale (`:204`) and calls `repair_output` last (`:218`).
- **Ten learned methods build their own features.** They are the nine learned
  entropic methods and the KBC MLP. Each writes
  `self.feature_normalize(self.build_features(fields), cells=self.acting_cells(fields))`
  or the three calls apart. `TauNet` receives normalized features from its type, and
  `Corbetta` reads the populations and has no features.
- **No `cure_input` exists.** `repair_output` exists on `EntropicBGK` only (`:139`), and
  Newton overrides it.
- **The route** is the class flag `gathers_acting` (`common/base_collision.py:113`), set
  to `False` on `MRT`, `KBC`, `Piecewise` and `EntropyLimiter`, and set on the instance
  by the entropic MLP (`entropic/learned/mlp.py:95`).

### The learned bases

| Class                    | File                                              | Body                                             | Subclasses |
| ------------------------ | ------------------------------------------------- | ------------------------------------------------ | ---------- |
| `LearnedCollision`       | `common/learned_collision.py:41`                  | the constructor, `check_filter`, `arm_network`   | the four below |
| `LearnedEntropicBGK`     | `entropic/entropic.py:221`                        | a docstring only                                 | 9 methods  |
| `LearnedKBC`             | `kbc/kbc.py:466`                                  | a docstring only                                 | `KBCMLP`   |
| `FullyLearned`           | `learned/learned_collisions.py:24`                | `relaxes` and `accepts_filter`, no function      | `Corbetta` |
| `LearnedRelaxationRate`  | `learned_relaxation_rate/learned_relaxation_rate.py:34` | `forward`, `predict_rate`, `variables`, more | `TauNet`   |

All five are public names (`neurde/public.py:180-191`, `neurde/api/collisions.py`).

## Review of the gather-route plan

The plan was read against `63379bd`. It was written against `750c956`, which differs
from `63379bd` in the collisions by about thirty lines of `common/learned_collision.py`
only. Its design is sound and is adopted as Part A. The probe behind G2 and G3 is
`gather_route_review/route2_probe.py` in the evidence folder: it sets the flag
`gathers_acting` by hand, which is what the config field will do.

| No. | Finding                                                                                                                                                                                                                                                                                                                                                              | Amendment in Part A                                                                                                                                                              |
| --- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| G1  | **Task 1 leaves the entropic MLP broken.** Step 5 deletes the class flag and line 95, and says "The entropic MLP keeps its body for now". The body reads `self.gathers_acting` on every call (`entropic/learned/mlp.py:116`), so every call raises `AttributeError`. Step 6 expects one failing test, and Step 7 commits. Read from the code, not run.                  | The body of the entropic MLP is rewritten in Task 1, with its test (`test_mlp.py:297`).                                                                                          |
| G2  | **"MRT works in the other route" does not hold for central moments and an empty filter.** `mrt/recursive_regularized` in route 2 with a filter that keeps no cell raises `RuntimeError: cannot reshape tensor of 0 elements` (`mrt/modal.py:452`). Its Review focus 3 names Newton and the two MLPs only. Measured.                                                    | Every routed collision is tested with a filter that keeps no cell, in both routes. The central-moment relaxation returns its input when it holds no cell.                         |
| G3  | **Two numeric collisions are not bit-identical between the routes.** `stability_eps` of the piecewise collision and `F_collided` of the central-moment MRT differ by `3.5e-18`. `test_the_two_routes_agree` asserts `torch.equal` for the numeric methods, so it would fail. Newton, the closed form and the raw-moment MRT are equal. Measured. | That test uses `assert_close(rtol=0, atol=1e-15)` for those two outputs and `torch.equal` for the others.                                                                         |
| G4  | **The idiom `self.gather_acting(cells, cells)` is given `None`.** The entropic MLP row writes it with no guard, and `cells` is `None` when every cell acts. It returns `None` at run time, but the signature says `field: Tensor`, so `ty check` refuses the call. Newton's row writes the guard. Read, not run.                                                       | The signature becomes `field: Tensor \| None` with one overload, or both MLPs write Newton's guard. D20 chooses.                                                                 |
| G5  | **The consequence for Corbetta is inferred, not answered.** The plan says that answer 8 "accepts" that a solid cell holding `nan` gives `nan` gradients to every weight. Answer 8, as quoted, is about the zero input. Today Corbetta gathers, so it never reads a solid cell. No test covers the new case.                                                          | Built as that plan writes it. The question is in the issue note (D21). The plan author did not check whether a shipped case holds `nan` in a solid cell.                         |
| G6  | **Corbetta's refusal is in `__init__`, the general refusal is in `check_filter`.** A run with `evaluate_on_filtered: true` on Corbetta therefore starts a job before it is refused. The plan says so itself. Answer 8 says "You can make a check in the init function", which allows the other place.                                                             | Decided: `__init__` (answer 12).                                                                                                                                                 |
| G7  | **Two line numbers are stale** after the merge: the refusal of a coupling scheme is at `common/learned_collision.py:111-122` (the plan says `:138`), and that file has 181 lines (the plan cites `:189`). The others that were checked are right.                                                                                                                    | Re-read before editing, as that plan says.                                                                                                                                       |
| G8  | **Two harnesses.** Its Task 1, Step 2 writes a baseline script for eight collisions. This plan has a wider one.                                                                                                                                                                                                                                                      | One harness, that of Task 0, which also records Newton's iteration map and statistics.                                                                                           |
| G9  | **Its Task 4 rewrites the plugin guide** (`docs/api/collisions.qmd:481-489`) for a body that Part B changes again.                                                                                                                                                                                                                                                   | The guide is rewritten once, in Task B4.                                                                                                                                         |

What the review confirmed: the entropy limiter and the KBC MLP work in route 1 only,
and Newton, the closed form, the piecewise collision and the raw-moment MRT run in both
routes with a normal filter and with an empty one.

## Design

### The sequence

| Step of the request                     | Code after this plan                                                                                             |
| --------------------------------------- | ---------------------------------------------------------------------------------------------------------------- |
| 1. unit normalize input                 | `normalized` opens: `normalize_units_data(fields, data=False)`. Nothing in a run (`is_normalized=True`).         |
| 2. cure_inputs                          | `cure_input(fields)`, inside `normalized`. A hook that does nothing by default.                                  |
| 3. data normalize inputs                | `data_normalize(fields, applied)`, on a class that sets `accepts_data_normalization`. No class does today.       |
| not named: the measuring bracket        | `measuring(fields, state_equilibrium)`, around steps 4 and 5.                                                    |
| 4. build features                       | `build_features(fields)`, when the collision has a feature normalization (`self.feature_norm is not None`).      |
| 5. calculate filter                     | `acting_cells(fields)` and `method_filter(fields)`.                                                              |
| 6. call the "collide" function          | `collide(fields, dist_label=..., state_equilibrium=..., features=..., cells=...)`, written by the type.          |
| 7. repair outputs                       | `repair_output(fields, dist_label=..., kept=...)`. A hook that does nothing by default.                          |
| 8. denormalize the data, then the units | `normalized` closes: `denormalize_units_data(fields, applied)`, which undoes the data and then the units.        |

```python
# common/base_collision.py
def forward(self, fields, *, dist_label=None, state_equilibrium=None, is_normalized=False):
    if dist_label is None and not self.sets_scale:
        raise ValueError(...)  # names the class and says that it needs a population (D8)
    with self.normalized(fields, is_normalized=is_normalized):  # steps 1, 2, 3; 8 on exit
        features = cells = kept = None
        measures = self.measures(dist_label)
        if measures:
            with self.measuring(fields, state_equilibrium):
                if self.feature_norm is not None:
                    features = self.build_features(fields)      # step 4
                cells = self.acting_cells(fields)               # step 5
                kept = self.method_filter(fields)
        self.collide(                                           # step 6
            fields,
            dist_label=dist_label,
            state_equilibrium=state_equilibrium,
            features=features,
            cells=cells,
        )
        if measures:
            self.repair_output(fields, dist_label=dist_label, kept=kept)  # step 7

@contextmanager
def normalized(self, fields, *, is_normalized):
    applied = None if is_normalized else self.normalize_units_data(fields, data=False)
    try:
        self.cure_input(fields)                                 # step 2
        if applied is not None and self.accepts_data_normalization:
            self.data_normalize(fields, applied)                # step 3
        yield
    finally:
        if applied is not None:
            self.denormalize_units_data(fields, applied)        # step 8
```

- **Why `cure_input` sits inside `normalized`.** The request puts it between the unit
  and the data normalization. Today one call, `normalize_units_data`, does both. The
  sketch calls it for the units only, which is what every collision does today, and
  calls `data_normalize` after the cure. The pre-pass of the fit
  (`neurde/training/fitting.py:99`) opens the same bracket, so it cures too. D18 holds
  the alternative.
- **What the reordering of step 3 changes.** Nothing today, because no class accepts a
  data normalization. For a future class, a carrier that the data normalization refuses
  is refused after its units were converted, and the `finally` converts them back.
  `tests/solver/lbm/collisions/common/test_learned_collision.py:335-360` holds the tests
  of `accepts_data_normalization`, and Task B2 extends them to this order.
- **The features are raw.** The method normalizes them (answer 17 of the normalization
  plan) and gathers them (the gather-route plan).

### Where the sequence departs from the request, and why

1. **The measuring bracket.** The features and the filter of an entropic collision
   must see the state equilibrium on a forced step, and the relaxation must see the
   `Feq` of the carrier. So the base opens the bracket around steps 4 and 5 and closes
   it before `collide`. `EntropicBGK.collide` opens it a second time around its hook
   (D13).
2. **A call that measures nothing.** The entropic collision of a second population
   (`G`) reuses the scale of the mass population. It builds no features and evaluates
   no filter, today and after. `measures(dist_label)` says so.
3. **The base does not gather.** The request says "After moving the filter capabilities
   to the BaseCollision class". The base evaluates the filter. Each method gathers what
   it reads and scatters what it writes, with the one pair of functions that the
   gather-route plan keeps in `BaseCollision`.
4. **`collide` per type, not per pair (decided, answer 10).** Twelve entropic methods
   share one relaxation and one repair, which their type holds in `collide`.

### The switches

| Name                                              | Default                                             | Who overrides it                                              | What reads it                                         |
| ------------------------------------------------- | --------------------------------------------------- | ------------------------------------------------------------- | ----------------------------------------------------- |
| `measures(dist_label) -> bool`                    | `self.accepts_filter or self.feature_norm is not None` | `EntropicBGK`: `dist_label in (None, self.mass_label)`      | `forward`                                             |
| `sets_scale: ClassVar[bool]`                      | `False`                                             | `True` on `EntropicBGK`, `KBC`, `LearnedRelaxationRate`       | `forward` (D8) and `measuring` (the `time_scale` stopgap) |
| `measures_from_state_equilibrium: ClassVar[bool]` | `False`                                             | `True` on `EntropicBGK`                                       | `measuring` (the exchange of `Feq`)                   |
| `acting_cells(fields)`                            | today's body                                        | `MRT`: `None` with `sigma`. `EntropyLimiter`: `None` in the mode `median`. | `forward`                                |

- **Three switches, where the second revision had four.** The classmethod
  `computes_every_cell(config)` is replaced by two overrides of `acting_cells`, which
  hold the line that each class writes today (`mrt/mrt.py:216`,
  `entropic/numeric/entropy_limiter.py:239`).
- **`measuring` reads the two flags.** It exchanges `Feq` only when
  `measures_from_state_equilibrium` is set, and sets a missing `time_scale` only when
  `sets_scale` is set. So `BGK`, `MRT` and `Corbetta` enter a bracket that does nothing,
  and a call of theirs that raises today on a missing `time_scale` still raises (D4).
  `KBC` and `LearnedRelaxationRate` keep the `Feq` of the carrier, as today.
- **`BGK` measures nothing.** It accepts no filter and has no features, so the default
  of `measures` is false, and a run mask is not read, as today.

### `collide`, per type

Every `collide` has the signature
`collide(self, fields, *, dist_label, state_equilibrium, features, cells) -> None`. Each
body is today's `forward` body without the unit bracket.

| Type                    | What `collide` holds                                                                                                                                                                             |
| ----------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `BGK`                   | The relaxation.                                                                                                                                                                                  |
| `MRT`                   | The check of the label, the gathers, the relaxation and the scatter. It reads `cells` in place of calling `acting_cells`.                                                                        |
| `EntropicBGK`           | `if self.measures(dist_label):` the measuring bracket around `self.entropic_scale(fields, features=features, cells=cells)`. Then the relaxation, when there is a population.                     |
| `KBC`                   | The check of the label. `if dist_label is None and cells is None:` the hook alone. Otherwise the split, the hook and the relaxation. `cells is None` replaces `not self.has_acting_cells(fields)`. |
| `LearnedRelaxationRate` | `self.predict_rate(fields, features=self.feature_normalize(features, cells=cells))`, then the relaxation.                                                                                        |
| `Corbetta`              | The network and the scatter. It reads `cells` in place of calling `acting_cells`.                                                                                                                |

- **`KBC` and `LearnedRelaxationRate` do not open the bracket again.** Their bracket
  only sets a missing `time_scale`, which the bracket of the base has set and which
  stays on the carrier.
- **Two checks move later.** `KBC` and `MRT` refuse a label as the first statement of
  their `forward`. After the change the base has built the features and the filter
  before `collide` refuses. Only a call that raises is affected.
- **`LearnedRelaxationRate` normalizes in the type, not in the method.** That is
  today's code and it is kept. It differs from the wording of answer 17 (D22).

### The hooks and their contracts

- `entropic_scale(self, fields, *, features, cells) -> None`, on `EntropicBGK` and `KBC`
  and their 14 methods. `features` is the raw feature tensor, or `None` for a method
  without a network. `cells` is the acting cells, or `None`.
- `predict_rate(self, fields, *, features) -> None` is unchanged.
- **A learned method that accepts a filter**, after Parts A and B:

  ```python
  def entropic_scale(self, fields, *, features, cells):
      features = self.gather_acting(features, cells, 0.0)
      features = self.feature_normalize(features, cells=...)  # the gathered cells (G4)
      y = run_per_cell(self, self.mlp_model, features, flops="collision/entropic_mlp")
      alpha = bound_to_interval(self.feature_denormalize(y), *self.config.scale_bounds)
      fields.mesoscopic["entropic_scale"] = self.scatter_acting(alpha, cells, ELBM_BGK_ALPHA)
  ```

- **A learned method that refuses a filter** writes
  `features = self.feature_normalize(features, cells=cells)`. With a run mask `cells`
  is the fluid cells, as today.
- **`cure_input(self, fields) -> None`** and
  **`repair_output(self, fields, *, dist_label, kept) -> None`** are on `BaseCollision`
  and do nothing there. `repair_output` moves from `EntropicBGK` with its signature.
  Newton's override stays.
- **A subclass that defines `forward` is refused** when the class is defined, by
  `BaseCollision.__init_subclass__`, with a `TypeError` that names `collide` (D14). The
  test plugin `tests/solver/lbm/collisions/test_collision_plugin.py:45` and the guide
  `docs/api/collisions.qmd:417` write a `forward` today.

### The learned type bases (request 4 and 9)

- `LearnedEntropicBGK` and `LearnedKBC` are deleted. The nine learned entropic methods
  inherit `LearnedCollision[ConfigT], EntropicBGK[ConfigT]`, and `KBCMLP` inherits
  `LearnedCollision[ConfigT], KBC[ConfigT]`, in that order. Ten classes then state the
  order that two classes stated before. The method resolution order of each is today's
  without the deleted class.
- **This is a breaking change.** `AGENTS.md:633`: "Moving or removing a listed name is a
  breaking change." No name has to be exported in their place: `LearnedCollision` is
  public already.
- **It reverses a sentence of another note.** Answer 7 of
  [normalization_schemes.md](normalization_schemes.md) says that the learned methods of
  this plan "inherit the two type bases that this plan keeps". Those bases held two
  members then. Answers 25 and 26 removed both, and request 9 follows from that.
- The config classes `LearnedEntropicBGKCollision`, `LearnedKBCCollision` and
  `LearnedScaleCollision` hold fields and stay.
- `LearnedRelaxationRate` stays: it is the class of a type and holds its `collide`.
  `FullyLearned` is D19.

### `scoped_variables` goes (request 6)

- The classmethod is at `common/base_collision.py:237`. `BaseCollision.__init__` calls
  it at `:161`, which is the only call in the package. No subclass overrides it.
- Its body moves into the constructor in place of the call, with the same expressions:

  ```python
  self.field_catalog = component_variables(
      spatial_ndim=context.grid.D,
      dist_labels=self.input_spec.input_dists,
      observable_labels=observable_labels,
      mesoscopic_labels=("time_scale", "momentum_time_scale"),
  ).with_variables(
      *(
          population(f"{label}_collided", owner=type(self).__name__, record=False)
          for label in self.input_spec.input_dists
          if not label.endswith("eq")
      ),
      fluid_mask_field(context.grid.D, owner=type(self).__name__),
      *type(self).variables(context.grid.D),
  )
  ```

- Two test helpers call the method on the class:
  `tests/solver/lbm/collisions/entropic/numeric/test_entropic.py:29` and
  `tests/support/sensor_fields.py:39`. Each builds its table from `component_variables`
  and adds `.with_variables(*EntropicBGK.variables(2))`. The first also names
  `F_collided` and `G_collided` among its populations. The second is the only caller of
  the parameter `mesoscopic_labels`, which goes with the method.
- **Measured on `616bad8`** (`scoped_variables/` in the evidence folder): the four test
  files that reach the method hold 29 tests, and all 29 pass with what the rewritten
  helpers build. The helpers were emulated by a plugin, not edited.

### `reads` (backlog item 1)

The backlog asks whether `reads` can leave the collision classes. It cannot without a
cost: `BaseCollision.__init__` adds the reads of its filter (`:171-172`), `Corbetta`
adds `time_scale` when it has a filter (`learned/corbetta.py:240-241`), the solver
refuses a run in which a collision reads a name that nothing declares, and the plugin
guide documents the attribute. The plan author recommends that it stays (D6). The trial
behind this was run on `5cbe891` and not repeated.

## The gate

- **The harness** is `/pscratch/sd/k/khegazy/neurde/gate/forward_baseline_5cbe891/`
  (`capture.py`, `compare.py`). At `5cbe891` it captured 1,344 scenarios and 57,491
  tensors: every registered pair, alone and inside a solver, with and without a filter,
  a run mask, a force and reduced precision, with gradients, a short training run, the
  recorded errors of the calls that fail, and seven compiled runs.
- **It does not run on `63379bd`.** It calls `model.observe` and `model.fit`
  (`capture.py:688-690`), which the normalization merge replaced by `feature_observe`
  and `feature_fit`, and its configs name the old front end. Task 0 ports it.
- **Three captures.** `B0` at `63379bd`. `B1` at the end of Part A. The head after each
  task of Part B is compared with `B1`.
- **Expected differences.** `compare.py` gains `--expected <file>`, which lists the
  names that may change and how. It exits with 0 exactly when the differences are the
  listed ones.
  - `B0` to `B1`: the filtered entropic MLP and Corbetta, to roundoff, in every
    scenario with a filter or a run mask. New scenarios with `evaluate_on_filtered`.
    Nothing else.
  - `B1` to the end of Part B: the errors of the calls with no population on `BGK`,
    `MRT` and `Corbetta` (a `ValueError` in place of a `TypeError`). The gradient
    scenarios of the KBC MLP, if D3(a) is chosen and they differ. Nothing else.
- **What the harness must see, and did not at `5cbe891`.** The gradient with respect to
  the input populations. A rollout of five differentiable steps for every learned
  collision. A compiled Newton with a threshold filter that has a calculator. Newton's
  iteration map and its eight statistics (for Part A).
- **Conditions.** Four threads on one node type. The same `PYTHONHASHSEED`. CPU first.

## Risks

1. **Gradients of the learned KBC (D3).** On `5cbe891` a prototype of the first design
   kept every forward value and moved the gradient with respect to the input `F` of the
   KBC MLP by `1e-16` relative, and the parameter gradients from three rollout steps on.
   The cause was inferred: reverse-mode differentiation sums the contributions to `F` in
   the order in which the operations were recorded, and the design moved one of them
   before the split. Part B still builds the features before the split. The feature
   normalization no longer moves. Not measured on today's code.
2. **Work that moves into compiled code.** `Newton.entropic_scale` runs under
   `@torch.compiler.disable` (`entropic/numeric/newton.py:107`) and calls `acting_cells`
   inside. After Part B, `acting_cells` runs in `forward`, which a run compiles with the
   whole step. A threshold filter with a calculator does arithmetic before its
   comparison, so a compiled run could select a different cell at the cutoff. Task 0
   adds the scenario. If it differs, Newton evaluates the filter itself, under the same
   exclusion.
3. **`__init_subclass__` on a generic class.** `BaseCollision[ConfigT]` uses the generic
   syntax of Python 3.12. The refusal of `forward` was not tried on it.
4. **Plugins outside the repository.** A method plugin that writes
   `entropic_scale(self, fields)` fails with a `TypeError` on the two new keywords. A
   type plugin that writes `forward` fails when its class is defined. A caller of
   `scoped_variables` fails with an `AttributeError`. All three failures are loud. The
   plan author has no access to such plugins.
5. **The port of the harness may hide a difference.** `B0` is captured with a harness
   that was edited. Task 0 captures it twice and checks that the port changes no
   scenario name that still applies.
6. **GPU.** No capture was run on a GPU. Task 0 submits one job to the debug queue.

## Tasks

- Run every command from the root of the worktree with `.venv/bin/python`.
- **The checks that end every task:** the CPU gate and the compiled gate against the
  capture that the task names, each with its file of expected changes; `ruff check .`;
  `ruff format .`; `ty check neurde tests`; `.venv/bin/python scripts/layering.py`.
- A file list below was built with `git grep` at `63379bd`. Build it again before
  editing.

### Task 0: the branch and the gate

**Blocked by:** nothing.

- [ ] **Step 1.** Create the branch `collision_forward_in_base` from `main` (answer 11),
      and push it under that name only. Commit this note and
      [collision_gather_route.md](collision_gather_route.md), which are untracked files
      of the worktree, and run `.venv/bin/python scripts/notes_index.py`.
- [ ] **Step 2.** Port `capture.py` to `63379bd`: the fit through
      `fit_learned_models`, the key `feature_normalization` in the configs. Add what
      [The gate](#the-gate) lists under "must see". Add `--expected` to `compare.py`.
- [ ] **Step 3.** Capture `B0` twice, with and without `--compile`, and compare.
      Expected: identical. Record the counts of scenarios, tensors and failing calls in
      this note.
- [ ] **Step 4.** GPU: give `capture.py` a `--device` option with deterministic
      algorithms, capture twice in one job of the debug queue charged to `m4790`
      (answer 11), and compare. If the two captures differ, record the largest difference and write in
      this note that bit-for-bit equality is not gated on GPU.

### Part A: the two routes

Part A is Tasks 1 to 3 of [collision_gather_route.md](collision_gather_route.md), as
written there, with these amendments from [its review](#review-of-the-gather-route-plan).

**Blocked by:** D20.

- **The zero input stays (answer 13).** The two MLPs and the entropy limiter keep the
  zero that they read outside the acting cells, through the `outside` argument of
  `gather_acting`, as that plan writes it. The question is the issue note
  [learned_inputs_outside_the_acting_cells.md](../issues/learned_inputs_outside_the_acting_cells.md).
- **Corbetta refuses in `__init__` (answer 12),** as that plan writes it. Its network
  reads every cell with no zero input and no guard, also as that plan writes it. What
  a solid cell that holds `nan` then does to the gradients is in the same issue note.

- [ ] **Task A1** (its Task 1: the config field and the switch). Amendments: its Step 1
      and Step 2 are Task 0 here (G8). Its Step 5 also rewrites the body of the entropic
      MLP and its test `test_mlp.py:297`, so that its Step 6 passes whole (G1). The
      helper `gather_acting` takes the form that D20 chooses (G4).
- [ ] **Task A2** (its Task 2: every method in both routes). Amendments:
      `test_the_two_routes_agree` uses a tolerance of `1e-15` for `stability_eps` and
      for the central-moment MRT (G3). A new test runs every routed collision, in both
      routes, with a filter that keeps no cell, and the central-moment relaxation
      (`mrt/modal.py:402, 452`) is made to return its input when it holds no cell (G2).
      Its Step 6 compares with `B0` through the harness.
- [ ] **Task A3** (its Task 3: the default route compiles whole). No amendment.
- [ ] **Task A4.** Run the checks against `B0`. Expected: the differences listed in
      [The gate](#the-gate), and no other. Capture `B1`, with and without `--compile`.
      Its Task 4 (the documentation) is done in Task B4 (G9).

### Task B1: the two empty learned bases go

**Blocked by:** D7 (where the breaking change is announced).

**Files.** Build the list with
`git grep -n -w -E "LearnedEntropicBGK|LearnedKBC" -- neurde tests docs`. At `63379bd`:

- Code: `entropic/entropic.py`, `kbc/kbc.py`, `kbc/learned/mlp.py`, the nine method
  files of `entropic/learned/`, `entropic/learned/entropy_root_core.py`,
  `common/learned_collision.py` (the header), `neurde/api/collisions.py`,
  `neurde/public.py`.
- Tests: `tests/support/solvers.py` (the helper `learned_entropic_for`),
  `common/test_learned_collision.py`, `entropic/learned/test_jacobian_probe.py`,
  `kbc/learned/test_mlp.py`, `tests/training/test_amp.py`, `test_fitting.py`,
  `test_mixture_training.py`, `test_recorded_inputs.py`, and the public snapshot.
- Docs: `_quartodoc.yml`, `api/collisions.qmd`, `api/index.qmd`,
  `contributing/glossary.qmd`, `kinetic-theory/solver-and-run.qmd`.

- [ ] **Step 1.** Change the bases of the ten classes and delete the two classes. In
      the tests, `isinstance(model, LearnedEntropicBGK)` becomes
      `isinstance(model, LearnedCollision) and isinstance(model, EntropicBGK)`.
- [ ] **Step 2.** Regenerate the public snapshot
      (`PYTHONPATH=$PWD .venv/bin/python scripts/public_snapshot.py`) and read its diff.
      Expected: the two classes leave, and nothing else changes. The snapshot test is
      the test of this task.
- [ ] **Step 3.** Update the docs listed above. Run the checks against `B1`. Expected:
      every scenario identical. Commit:
      `A learned method inherits LearnedCollision and its type directly`.

### Task B2: one `forward`, six `collide`

**Blocked by:** D3 (Step 5 only), D4, D8, D13, D14, D18.

**Files.**

- Code: `common/base_collision.py`; the six type files; the 14 method files that write
  `entropic_scale`; `neurde/training/fitting.py:99` (it opens the two brackets itself).
- Tests that call or replace a hook or write a `forward`: build the list with
  `git grep -n -E "entropic_scale\(|def forward|\.measuring\(|\.normalized\(" -- tests`.
  It holds at least `common/test_realization_plugin.py`,
  `tests/solver/lbm/collisions/test_collision_plugin.py`,
  `common/test_acting_cells.py` and `tests/contracts/test_guide_collisions.py`.

- [ ] **Step 1.** Write the failing tests in
      `tests/solver/lbm/collisions/common/test_forward_sequence.py`:
  - A subclass of `BaseCollision` that defines `forward` raises a `TypeError` that
    names `collide` (D14).
  - The order of the calls of a filtered `entropic/mlp` called alone, recorded by
    wrapping the methods: `normalize_units_data`, `cure_input`, `build_features`, the
    filter's `mask`, `method_filter`, `collide`, `feature_normalize`,
    `feature_denormalize`, `repair_output`, `denormalize_units_data`.
  - On a forced step of a filtered `entropic/mlp`, `build_features` and the filter see
    the state equilibrium as `Feq`, and the relaxation sees the `Feq` of the carrier.
    On a forced step of a filtered KBC closed form, the filter sees the `Feq` of the
    carrier.
  - A population that is not the mass population builds no features and evaluates no
    filter on an entropic collision.
  - `BGK`, `MRT` and `Corbetta` raise a `ValueError` that names the class when
    `dist_label` is `None` (D8).
  - `MRT` with `sigma` and the limiter in the mode `median` receive `cells=None` on a
    carrier with a run mask, and each still refuses a filter in its config.
  - `BGK` called alone with a viscous time and no `time_scale` still raises (D4).
  - A collision whose `cure_input` writes a marker has cured before a data
    normalization of a class that accepts one, and the pre-pass cures too (D18).
- [ ] **Step 2.** Write on `BaseCollision`: `forward`, `collide`, `cure_input`,
      `repair_output`, `measures`, `sets_scale` and `measures_from_state_equilibrium`.
      Change `normalized` and `measuring` as [The sequence](#the-sequence) and
      [The switches](#the-switches) say. Run `ty` now, before any type is converted.
- [ ] **Step 3.** Convert `BGK`, `Corbetta`, `MRT` and `LearnedRelaxationRate`, one at
      a time, with the checks against `B1` after each. A type that is not converted yet
      keeps its own `forward`.
- [ ] **Step 4.** Convert `EntropicBGK` and its 12 methods together, then `KBC` and its
      2 methods together, with the checks after each. A type and its methods cannot be
      separated: in between, a method would build its features twice or not at all.
- [ ] **Step 5.** The learned KBC, by D3. With D3(a), nothing more: the checks of Step 4
      show the gradient differences and no other. With D3(b), a class flag makes the
      base leave the features of `KBCMLP` alone, and `KBCMLP.entropic_scale` builds
      them after the split, as today. The checks then show no difference at all.
- [ ] **Step 6.** Add `__init_subclass__` to `BaseCollision`, now that no class defines
      `forward`. Change the test plugin to write `collide`.
- [ ] **Step 7.** Run the whole suite
      (`.venv/bin/python -m pytest -n 4 --dist worksteal -q`) and regenerate the public
      snapshot. Expected diff: `forward` leaves the six type classes and stays on
      `BaseCollision` with a default for `dist_label`; `collide`, `cure_input`,
      `measures` and the two flags join `BaseCollision`; `repair_output` moves from
      `EntropicBGK` to `BaseCollision`; every `entropic_scale` gains two keywords. Run
      the checks, and the GPU capture if Task 0 kept it. Commit:
      `One forward in BaseCollision, and a collide per collision type`.

### Task B3: `scoped_variables` goes

**Blocked by:** D7 for the announcement. It touches only the constructor, so it can run
at any point after Task 0.

- [ ] **Step 1.** Write a test in
      `tests/solver/lbm/collisions/common/test_base_collision.py`. No test of the
      collisions reads `field_catalog` today. The test builds the collision of the case
      `testing/minimal_weakly` alone, with the helper `standalone_collision_for` and
      `task="simulate"`. It asserts that the `field_catalog` holds the populations `F`,
      `F_collided` and `Feq`, the mesoscopic variables `entropic_scale`,
      `momentum_time_scale` and `time_scale`, and the obstacle field `fluid_mask`.
      Expected: it passes before the change.
- [ ] **Step 2.** Move the body into `BaseCollision.__init__` and delete the method.
      Move the description of what the catalog holds to the docstring of
      `field_catalog` (`:137-138`).
- [ ] **Step 3.** Rewrite the two test helpers. Run `test_entropic.py`,
      `entropic/numeric/test_entropy_limiter.py`,
      `tests/solver/lbm/subgrid/test_shock.py`,
      `tests/subgrid/test_shock_viscosity_registry.py` and the test of Step 1.
      Expected: 29 passed, and the new test.
- [ ] **Step 4.** Regenerate the public snapshot and read its diff. Expected: the one
      line of `scoped_variables` leaves `BaseCollision`. Run the checks against `B1`.
      Commit: `A collision builds its catalog in its constructor`.

### Task B4: the documentation, the backlog and the hand-over

**Blocked by:** D6, D7, D16.

- [ ] **Step 1.** Rewrite the plugin guide (`docs/api/collisions.qmd`) once, for both
      parts: a type plugin writes `collide`; a method plugin writes
      `entropic_scale(self, fields, *, features, cells)`; a learned method that accepts
      a filter writes the body of [The hooks](#the-hooks-and-their-contracts); one
      sentence names `evaluate_on_filtered`. Update `learned-closures/collision.qmd`,
      `kinetic-theory/fields.qmd` and `utils/normalization.qmd` where they describe a
      `forward` of a type, and the rows of
      [normalization_schemes.md](normalization_schemes.md) that name `gathers_acting`.
- [ ] **Step 2.** With D6(a): write into the docstring of `ReadsVariables`
      (`neurde/fields/variables/reads.py`) that a collision's list holds the reads of
      its filter.
- [ ] **Step 3.** Announce the breaking changes where D7 says: the two learned bases,
      `scoped_variables`, the keywords of `entropic_scale`, and `forward` on a subclass.
- [ ] **Step 4.** Move what lasts of the two plan notes into the docs, delete both
      notes, and run `scripts/notes_index.py`. Do with the harness what D16 says. Run
      the whole suite and the checks. Push the branch under its own name.

## Out of scope

- The equilibrium that a filter sees under a force. This plan keeps today's behaviour
  of every collision and gives it one home, the flag `measures_from_state_equilibrium`.
  The note
  [forced_filter_mask_equilibrium_differs_by_collision.md](../issues/forced_filter_mask_equilibrium_differs_by_collision.md)
  owns the question.
- The stopgap that sets `time_scale` from the viscous time. The note
  [collision_alone_time_scale_from_the_physics.md](../issues/collision_alone_time_scale_from_the_physics.md)
  owns it.
- A collision that accepts a data normalization. The sequence gives it a place and no
  collision uses it.
- One defect that the old baseline recorded and that the plan author did not verify on
  today's code: the model `entropic_mlp_tau` trains but cannot run in a solver
  (`KeyError` on `viscous_time_F`).

## Decisions for the maintainer

The tasks are written for option (a) of each. The plan author recommends (a) unless a
line says otherwise. The numbers of the second revision are kept, so that the notes that
cite them stay right.

**Closed since the second revision.** D1 and D15 (the order of the plans: decided). D5
(`cure_input` and `repair_output` are on the base: the request names both). D9 (the ten
repeated lines: gone). D11 (the data denormalization is `data_denormalize` of
`Normalize`; the output of a network is denormalized in the method, by answer 17). D12
(the base evaluates the filter and the method gathers: fixed by the gather-route plan).
D17 (the test of `accepts_filter` inside the pair: that plan keeps it).

**Decided on 2026-12-26.** D2: the six types write `collide`, and a method writes the
function of its type (answer 10). D10: the branch is `collision_forward_in_base`, a
name the plan author picked, and GPU jobs go to the debug queue (answer 11). D21, the
place of Corbetta's refusal: `__init__` (answer 12). The open question of the
gather-route plan is left as an issue (answer 13).

**Readings of the request**

- **D19. `FullyLearned`.** It holds `relaxes` and `accepts_filter`, no function, and
  has one subclass. (a) It stays, as the class of the type `learned`, and holds no
  `collide`: `Corbetta` writes it. (b) It is deleted, `Corbetta` takes its two
  attributes, and a public name leaves.

**Changes of numbers or behaviour**

- **D3. The gradients of the learned KBC.** (a) Accept a difference at rounding level,
  if the gate finds one, as a documented exception. A training run of `KBC/mlp` whose
  rollout has three or more differentiable steps would then no longer reproduce the
  weights of `main` bit for bit. That consequence is reasoned from the older probe, not
  from a training run. (b) Keep them identical with one class flag, one condition and
  one line; `KBCMLP` is then the one collision whose features the base does not build.
  The plan author recommends waiting for the measurement of Task 0 before choosing.
- **D4. The measuring bracket for `BGK`, `MRT` and `Corbetta`.** (a) It does nothing
  for them, so no call changes. (b) It sets a missing `time_scale` for every collision.
  Then calls that raise today succeed, and a stopgap that an open issue wants removed
  spreads from three types to six.
- **D8. A call with no population on a type that sets no scale.** (a) A `ValueError`
  from `forward`. (b) No check: the call fails on `dists[None]`.
- **D21. Corbetta and the solid cells (G5).** After Part A, Corbetta's network reads
  every cell. The place of its refusal is decided (answer 12). Not answered: what a
  solid cell that holds `nan` should do. (a) Build it as the gather-route plan writes
  it, with no guard and no test, and keep the question in the issue note. (b) Corbetta
  keeps the gather under a run mask. The build follows (a) unless the maintainer says
  otherwise.

**The shape of the code**

- **D13. How the entropic scale sees the state equilibrium.** (a) `EntropicBGK.collide`
  enters the measuring bracket a second time. (b) A step `measure` inside the bracket of
  the base, which `KBC` cannot use because its split comes first.
- **D14. A subclass that defines `forward`.** (a) It is refused when the class is
  defined. (b) It keeps running and skips the sequence, and the guide warns against it.
- **D18. Where `cure_input` sits.** (a) Inside `normalized`, between the units and the
  data normalization, as the request orders them. `normalized` then calls
  `normalize_units_data` for the units and `data_normalize` itself. (b) After the
  bracket opens, so the order is units, data, cure. `normalized` is not touched. No
  result differs today, because no collision accepts a data normalization and no class
  writes a `cure_input`.
- **D20. `gather_acting(cells, cells)` when `cells` is `None` (G4).** (a) The signature
  accepts `None` and returns it, with an overload so that a tensor in gives a tensor
  out. (b) Each caller writes `None if cells is None else ...`, as Newton does.
- **D22. Where `LearnedRelaxationRate` normalizes its features.** (a) In the type's
  `collide`, as today. (b) In `TauNet.predict_rate`, which is the wording of answer 17.
  `predict_rate` then takes `cells` too.

**The backlog and the process**

- **D6. `reads`.** (a) It stays. (b) Only filters hold it. (c) It becomes a property.
- **D7. Where the breaking changes are announced.** The repository has no changelog
  file. The pull request description is the only place the plan author found.
- **D16. The gate harness after the work.** (a) It is thrown away with this note.
  (b) `capture.py` and `compare.py` move to `scripts/` with a stored digest of the
  baseline, as a lasting check.

## Confidence

- **Sure, by reading `63379bd`.** What the six forwards, the hooks and the two brackets
  do. That `LearnedEntropicBGK` and `LearnedKBC` hold a docstring only. That
  `scoped_variables` has one caller in the package. That the entropic MLP reads
  `self.gathers_acting` on every call (G1).
- **Sure, by measurement on `63379bd`, CPU.** G2 and G3: the routes of the numeric
  collisions with a normal and an empty filter.
- **Sure, by measurement on `616bad8`.** The 29 tests of the helpers of
  `scoped_variables`.
- **Less sure.** That Part B keeps every forward value. Each `collide` holds the
  operations of today's `forward` in the same order, except that the features and the
  filter of `KBC` are built before its split, and that `method_filter` is read before
  the scale and not after. Both are argued by reading. No prototype of this revision
  was run. A prototype of the first revision reproduced the old baseline, on code that
  has since changed.
- **Less sure.** That `__init_subclass__` works on the generic class, that
  `acting_cells` inside compiled code selects the same cells for Newton, and that the
  port of the harness is faithful.
- **Not measured on today's code.** The gradients of the learned KBC (D3). GPU. Several
  ranks. Learned collisions under `torch.compile`.
- **Not checked.** Whether any shipped case holds `nan` in a solid cell (G5). Code
  outside this repository that calls a removed name.
- **Judgment of the plan author.** The names of the three switches, the amendments of
  the review, and the recommendations of D4, D13, D18 and D19.

## Connections

- **[collision_gather_route.md](collision_gather_route.md).** Part A. Its methods call
  `build_features` and `acting_cells` themselves; after Part B the base hands both in.
- **[normalization_schemes.md](normalization_schemes.md).** Built in pull request 11.
  It fixes where the feature normalization is called, and its answer 7 names this note.
- **The two open issue notes** on the equilibrium that a filter sees and on the time
  scale of a collision called alone. A single `forward` is the one place where each can
  be settled later, through the two flags that `measuring` reads.
- **The template-method pattern.** A base class fixes the order of the steps and a
  subclass fills one of them. The three switches are the cost of that pattern when the
  subclasses do not share every step.
- **Reverse-mode differentiation.** A change that keeps every forward value can still
  change gradients at rounding level, because gradient contributions are summed in the
  order in which the operations were recorded. A check of "bit for bit" therefore needs
  gradients with respect to inputs and over several steps, not only forward values.

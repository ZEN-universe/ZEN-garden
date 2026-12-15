# Plan: Clean up the component API in ZEN-garden v4 (sets, parameters, variables, expressions, constraints)

## Context

ZEN-garden v4 defines every set, parameter, mask, variable, expression and constraint as a small
declarative class with a final `build()` (see `zen_garden/model/component_types/`). The
foundation is sound. But a review of the base classes, the registries and about 20 concrete
components found three problems that make the code hard for developers and science students to
read and extend:

1. **Writing a constraint needs linopy and xarray expertise.** Counts across `elements/`:
   - `model_constructor.optimization_model.…` appears 265 times.
   - Manual `xr.align` / `align_like` appears 13 times.
   - `lp.merge(..., compat="broadcast_equals", join="outer", cls=LinearExpression)` appears 11 times.
   - The constant is summed over `_term` by hand 5 times.
2. **The five component types declare the same concepts differently.** This covers
   `indices` as list or tuple, mask inheritance, `symbol`, `index_relations` and
   `unit_category`. The validation code is copied between `variable.py` and `parameter.py`.
3. **Docstrings are boilerplate and the maths is hard to read.** 97 docstrings use the
   auto-generated "Construct `<summary>`" pattern and write LaTeX with `\\`. The `doc`
   fallback in `GenericConstraint`/`GenericExpression` is dead code.

**Goal:** a clean, consistent interface that is easy to use. A new constraint should read
almost like its formulation, and strict validation and runtime checks are kept or made stronger.
The work runs in three phases:
- Phase 1 changes no API.
- Phase 2 adds to the API without breaking anything.
- Phase 3 changes the API.

Each phase can be merged on its own. Results must stay numerically identical throughout.


---

## Phase 1: Clean-ups without API changes

### 1.1 Delete dead code
- Delete `ModelConstructor.construct_sets/params/vars/expressions/constraints` in
  `zen_garden/model/constructor.py:114-172`. Nothing calls them; `ModelConstructionService`
  does that work.
- Delete the `doc`-from-method-docstring fallback in
  `zen_garden/model/component_types/constraint.py:37-38` and `expression.py:50-51`.
  `GenericComponent.__init_subclass__` (`component.py:37-40`) has already set `cls.doc` by the
  time this code runs, so the fallback can never take effect.

### 1.2 Capability mixins: one small superclass per declaration field

**Principle:** the same concept is declared and checked the same way wherever it occurs. Each
type has **only** the fields that make sense for it. There is deliberately no shared base class
with all fields, because the fields don't nest (parameters have relations and units but no
masks; constraints have masks but no units). Each field therefore gets its own small
superclass (mixin), and each `Generic*` class combines exactly the mixins that fit it.

**Which field applies to which type:**

| Field | Meaning | Domain set | Relation set | Parameter | Variable | Expression | Constraint | Mask |
|---|---|---|---|---|---|---|---|---|
| `indices` | Sets the component is defined over | – (*is* an index) | – (`dimensions`) | ✓ | ✓ | ✓ | ✓ | ✓ |
| `index_relations` | Which sparse relations reduce the cross product | – | – | ✓ default relations + listed ones (see 1.6) | ✓ default relations + listed ones | ✓ default relations + listed ones | ✓ **optional**: only the listed relations, no defaults; default `()` = no extra restriction (see below) | – |
| `masks` | Data-dependent filter: valid entries that aren't built, to save solver size | – | – | – (data; a missing entry is just a missing number) | ✓ | ✓ | ✓ | – (`dependencies` instead) |
| `mask_default_value` | Value used for masked entries when results are read back ([postprocess.py:532](zen_garden/postprocess/postprocess.py#L532), [:699-703](zen_garden/postprocess/postprocess.py#L699-L703)) | – | – | – | ✓ | ✓ | – (a masked constraint simply doesn't exist) | – |
| `unit_category` | Physical dimension | – | – | ✓ | ✓ | ✓ | – for now (separate issue, see the note below the class headers) | – |
| `symbol` | LaTeX base symbol **without subscripts** (see 2.5) | – (`index_symbol` + `set_symbol` instead, see 2.5) | – | ✓ | ✓ | ✓ (today forbidden, `expression.py:55-56`) | – (a constraint is shown by its formulation) | – |

**Why constraints get only an *optional* `index_relations`:** a constraint is assembled from
its operands, so it already has rows only where they exist. When it is registered,
`registries/constraint.py:79-123` drops rows with no active variable and rows with a
non-finite right-hand side. That is implicit, though: if one operand is missing and another
exists, the row is still built and the missing term counts as 0 (`A ≤ B` becomes `0 ≤ B`). The
optional `index_relations` lets an author restrict the rows explicitly. When it is set,
`GenericConstraint.build` combines `resolve_indices(...).structural_mask` with the mask from
`combine_for_constraint`.
- **Decision:** constraints keep `index_relations` optional with default `()` and do **not**
  apply the default relations. Results stay identical. The field, its type and its validation
  are the same as for the other types (same mixin); only the class-level switch
  `apply_default_relations` differs (see 1.6).

**Implementation:**
- New module `zen_garden/model/component_types/building_blocks.py` with one mixin per field. Each
  mixin **declares** the field (annotation, default, docstring) and **validates and normalises**
  it in its own `__init_subclass__`, raising a `TypeError` with a clear message:

  | Mixin | Field(s) | Checks / normalisation |
  |---|---|---|
  | `HasIndices` | `indices` | Tuple accepted, stored as a tuple of non-empty strings, no duplicates. From 3.1 on, set classes are the only accepted input (turned into names), to keep the code homogeneous and easy to navigate. |
  | `HasIndexRelations` | `index_relations`, `exclude_relations`, `apply_default_relations` | `index_relations` and `exclude_relations`: tuples of `GenericRelationSet` classes, default `()`, no overlap between the two. `apply_default_relations` is a `bool` set once per `Generic*` class (`True` for parameters, variables and expressions; `False` for constraints), not by concrete components. Semantics in 1.6. |
  | `HasMasks` | `masks` | Tuple of `GenericMask` classes, **inherited from base classes** the same way for every type (today only variables do this, `variable.py:87-91`). |
  | `HasMaskDefault(HasMasks)` | `mask_default_value` | Set exactly when masks are present, checked in both directions (today `GenericExpression` checks only one). Only `0.0` for now. |
  | `HasUnit` | `unit_category` | Dict mapping str to int, required. |
  | `HasSymbol` | `symbol` | Non-empty string, required; base symbol without subscripts (see 2.5). |

- The `Generic*` classes combine the mixins exactly as in the table:
  ```python
  class GenericParameter(HasIndices, HasIndexRelations, HasUnit, HasSymbol, GenericComponent): ...
  class GenericVariable(HasIndices, HasIndexRelations, HasMaskDefault, HasUnit, HasSymbol, GenericComponent): ...
  class GenericExpression(HasIndices, HasIndexRelations, HasMaskDefault, HasUnit, HasSymbol, GenericComponent): ...
  class GenericConstraint(HasIndices, HasIndexRelations, HasMasks, GenericComponent): ...  # apply_default_relations = False
  class GenericMask(HasIndices, GenericComponent): ...
  ```
  - Each `Generic*` class keeps only its own checks, e.g. `variable_type` and bounds on `GenericVariable`.
  -  `HasUnit` on constraints would be cool. Please flag as a separate issue, so do not implement for now. Make sure whatever is done would be compatible with this change in the future.
    - Compatible by construction: the mixins are independent, so adding `HasUnit` to the bases of
      `GenericConstraint` later is enough to declare and validate the field. The unit check
      between LHS and RHS would be a separate step in `GenericConstraint.build`.
- **Pattern rules for the mixins** (cooperative multiple inheritance, written down in the module
  docstring and enforced by tests):
  - Mixins are **plain classes** (they inherit from `object`, except `HasMaskDefault(HasMasks)`),
    **not** from `GenericComponent`. They have no coupling to the component base, can be
    unit-tested in isolation without dummy `name`/`doc`, and follow the usual Python mixin convention.
  - `GenericComponent` is always the **last** base class of a `Generic*` class. The method
    resolution order is then mixins → `GenericComponent` → `ABC` → `object`. A test checks this
    for every `Generic*` class.
  - Every mixin's `__init_subclass__` calls `super().__init_subclass__(**kwargs)` **first**. That
    way `GenericComponent`'s checks (`name`, `doc`, no `build` override) always run before the
    mixin checks. The mixin then returns early for abstract classes, read via
    `cls.__dict__.get("_abstract_component", False)`. That needs no inheritance from `GenericComponent`.
  - Error messages use `cls.__name__` (the class name), so mixins don't depend on `cls.name`.
  - A mixin only touches its own field. Mixins never depend on each other, except
    `HasMaskDefault` extending `HasMasks`.
  - Mixins have no `build` logic; they are purely declaration and validation.
- **Generic code uses the mixins:** e.g. `ModelConstructionService._construct_masks`
  (`construction_service.py:147-159`) collects masks via `issubclass(component, HasMasks)`
  instead of looping over variables, expressions and constraints separately. The docs tables
  (2.5) choose their columns the same way.
- Move the rule "subclasses must not override `build`", which applies to **all** components,
  into `GenericComponent.__init_subclass__` (`component.py:30`). Delete it from the seven subclasses.
- Remove the copied check code in `variable.py:40-104`, `parameter.py:67-118`,
  `expression.py:46-78`, `constraint.py:33-55` and `mask.py:32-48`.
- Behaviour changes, each covered by a unit test:
  - Expressions and constraints now inherit `masks` from base classes.
  - Expressions now check that their `masks` are `GenericMask` classes.
  - Expressions now reject `mask_default_value` without masks.
  - `indices` must be a tuple everywhere (today variables and parameters also accept lists).
    The 19 list declarations are converted to tuples in the **same PR** (see 1.4); otherwise
    imports fail.
  - Constraints accept an optional `index_relations`. The default `()` keeps today's behaviour.
  - Explicit `index_relations` add to the default relations instead of replacing them (1.6).
- Unit tests for the mixins themselves (`tests/unit_tests/test_building_blocks.py`): each mixin
  alone on a plain test class, combinations with `GenericComponent`, abstract classes skipped,
  masks inherited across two levels, `GenericComponent` last in the bases of every `Generic*`
  class, and a clear error message for each invalid declaration.

### 1.3 Run the empty-set check the same way everywhere
- What the check means: a component is skipped when **one of its index sets has no members**
  in this model (e.g. `set_storage_technologies` is empty because the model has no storage).
  It does **not** forbid scalar components: with `indices = ()` the check passes (`all()` over
  nothing is `True`), so scalar parameters and expressions are always built. The objective
  relies on this: `_construct_objective` (`construction_service.py:206-253`) *requires* a scalar
  expression such as `total_cost` or `total_carbon_emissions` (`indices = ()`).
- Rename `_indices_are_nonempty` to `_index_sets_have_members` so the name says what it checks.
- Make it strict: today an index name that is not in the set registry counts as non-empty
  (`index not in sets or ...`, `component.py:28`), which hides typos and `GenericIndex` entries.
  Unknown names should raise.
  - *Implemented as:* a registered set is empty when it has no members; a declared
    `GenericDomainSet` that is not built in this model (its element type has no elements) counts
    as empty; structural indices (`GenericIndex`) have no registered members and are accepted;
    any other name raises a `KeyError`.
- ~~Move the check into the shared `build` preamble, so that it also runs for variables.~~
  *Not done:* skipping variables over empty sets broke 16 end-to-end tests, because expressions
  over non-empty sets sum over such variables (e.g. `flow_storage_charge` in a model without
  storage). Variables are therefore always registered, with zero entries when a set is empty;
  only expressions and constraints are skipped.
- A skipped component is still *declared* (`expressions.declare(cls)` runs first), so a
  consumer that reads it gets a clear "skipped because set X is empty" error (2.1) and not a
  `KeyError`.
- **Decision:** scalar aggregates such as `total_cost` that sum over optional parts (storage,
  transport, …) read a skipped part with an explicit default: `m.expr(X, default=0)`. Without
  `default`, reading a skipped component raises the error above. `default` only applies to
  components that were *skipped*; a component that is unknown or not built yet still raises.
- Delete `should_construct` overrides that only check `bool(sets[X])` when `X` is already in
  `indices`.
  - Examples: `storage_technology/constraints/storage_level_max_constraint.py`,
    `capacity_factor_storage_constraint.py`,
    `conversion_technology/constraints/capacity_factor_conversion_constraint.py`.
  - Keep the overrides that check configuration or data (e.g. `charge_storage_binary_constraint.py`,
    `carbon_emissions_*_overshoot_constraint.py`).
  - Check each one by hand. Delete an override only if its set is really in `indices`.

### 1.4 Normalise declarations (mechanical)
- Change the 19 `indices = [...]` to tuples, and `masks = [...]` to tuples.
- **Scope:** do not change how `own_parameters` and the rest of the `Element` setup work
  (`constructor.py:82-86`, `element.py:46-59`). That is done in a separate PR. Changes in this
  plan are limited to the component definitions and model construction.

### 1.5 Contract test across all components
- New `tests/unit_tests/test_component_contracts.py`. It goes through every component reachable
  from `ELEMENT_TYPE_CLASSES` (`zen_garden/elements/__init__.py`) and checks:
  - `name` is unique per type, and `doc` is a non-empty one-line string.
  - Variables, parameters and expressions have a `symbol`; domain sets have `index_symbol` and
    `set_symbol` (after 2.5).
  - Every name in `indices` is a known domain set or a `GenericIndex`.
  - Masks have indices that fit the component's indices.
  - (After 2.3) every constraint and expression has a `formulation`.
  - (After 2.5) the notation checks listed in 2.5.
- This test enforces the strict validation from now on.

### 1.6 Explicit relations add to the default relations
**Problem today:** `index_relations = "auto"` applies every relation with
`apply_by_default = True` whose dimensions match the component's indices (including subsets;
`SetRegistry._select_relations`, `registries/set_registry.py:299-342`). An explicit tuple
**replaces** that list. `FlowConversionInput`, `FlowConversionOutput` and `ConversionFactor`
therefore lose the technology–location relation without saying so. Harmless today, because
`RelationTechnologyLocation` places every conversion technology at every node
(`technology/sets/relation_technology_location.py:36-40`). But as soon as that relation becomes
restrictive, these components silently become denser.

**New semantics** (resolved in `SetRegistry._select_relations`):

```
applied = (defaults matching indices, if apply_default_relations) + index_relations - exclude_relations
```

- The `"auto"` string disappears. The default is `index_relations = ()`, i.e. "defaults only".
- `exclude_relations` is the explicit opt-out for the rare case where a default must not apply.
  Excluding a relation that would not apply anyway is an error (catches stale declarations).
- Constraints: `apply_default_relations = False`, so they apply only the listed relations (1.2).
- The existing ambiguity check for default relations stays. It runs after `exclude_relations`
  is applied, so excluding one of two ambiguous defaults resolves the ambiguity.
- Implemented: the LP fingerprint (`tests/end_to_end/fingerprint.py`) records the applied
  relations of every component and serves as the snapshot.

**Safety net:** the snapshot test of the applied relations (formerly in 3.5) moves here. It
stores `applied_relations` for every component of the end-to-end test models; any change shows
up in review. For the three components above, the snapshot gains `relation_technology_location`;
the result comparison (Verification 3) must show identical results.

**Docs:** the component tables show the applied relations per component ("exists only
where …").

---

## Phase 2: Additions (old hooks keep working)

### 2.1 A model view `m` for the hooks
- New `zen_garden/model/model_view.py` with class `ModelView`. It wraps a `ModelConstructor` and
  offers:
  - `m.var(X)`, `m.param(X)`, `m.expr(X)`, `m.mask(X)`, `m.sets[X]`, `m.config`, `m.relation(...)`.
  - Keyword options on `var`/`param`/`expr`: `restrict=True` (see below) and `default=0` for
    skipped components (see 1.3).
  - Clear error messages: "Expression X is not registered / not built yet / was skipped
    because its index set X has no members".
  - It records every component a hook reads, which drives the dependency check in 3.4.
- Add a typed `Protocol` for `m` (`ModelViewProtocol`). Hooks are annotated with the protocol,
  so tests can pass a lightweight fake view without building a model. `ModelView` must satisfy
  it; a static type check (or a runtime `isinstance` check with `@runtime_checkable`) in the
  unit tests enforces that.
- Pass it to the hooks: the base classes call the new `define(m)` if it exists, otherwise the old
  `get_constraint(model_constructor)` / `get_expression(...)`.
  - Hook name and form: `@staticmethod def define(m)`. It drops the `cls` noise and gives
    the same name for all types.
  - Consequence: hooks can no longer call helpers via `cls`. Two do today
    (`storage_technology/expressions/storage_net_energy_inflow.py:106`,
    `technology/expressions/capacity_growth_from_unbounded_market.py:78`); their helpers become
    module-level functions or are called by class name.
- `m.var(X, restrict=True)` (likewise `m.param`, `m.expr`) restricts the result to the subsets
  in the calling component's `indices`. For each dimension `d` of `X`, find the caller index `c`
  with `SetRegistry.is_subset(c, d)` (`registries/set_registry.py:144`), select the members of
  `c` and rename `d → c`. That removes manual `.sel(...)` + `.rename(...)` chains such as
  `storage_technology/expressions/capacity_growth_from_existing_capacity_energy.py:61-76`.
  - **Decision:** explicit opt-in, no automatic restriction. Some hooks need the parent set on
    purpose (e.g. sums over other nodes in the spillover expressions).
  - If a dimension matches several caller indices, raise an error instead of guessing.

### 2.2 Algebra helpers
- New module `zen_garden/model/algebra.py`, building on `zen_garden/model/linear_expression.py`
  and `zen_garden/utils/utils.py:191 align_like`:
  - `combine(*terms)`: wraps `lp.merge(..., compat="broadcast_equals", join="outer", cls=LinearExpression)`.
  - `align_to(data, like, fill=0.0)`: aligns a parameter or mask with an expression or variable.
  - `normalize_constant(expr)`: the `_term` constant sum, moved out of
    `expression.py:90-103`. Used by expression and constraint `build`.
- Align a parameter on the right-hand side to the left-hand side with one documented join rule,
  so constraints don't need manual `xr.align`.
  - Join rule: `left` (LHS coordinates win), and strict: raise an error when the parameter
    lacks left-hand-side coordinates. Use an explicit `align_to(param, lhs, fill=0.0)` when
    filling is intended.
  - **Implemented differently (finding):** linopy 0.6.7 does not drop a row with a NaN
    right-hand side; it turns the NaN into 0 while building the constraint (`x == nan` gives
    `rhs = 0`; pinned by `test_linopy_turns_a_missing_right_hand_side_into_zero`). So a missing
    parameter entry silently means 0, and `GenericConstraint.build` cannot detect it afterwards.
    The strictness therefore lives in `align_to(data, lhs, fill=None)`, which raises when `data`
    lacks coordinates of `lhs`. The construction-time constraints rely on missing pre-horizon
    additions meaning 0 and now say so with `fill=0.0`; the lifetime constraints use
    `fill=None`.
  - `normalize_constant` is used in `GenericExpression.build` and in hooks. A constraint has no
    constant (linopy moves it to the right-hand side), so `GenericConstraint.build` doesn't
    need it.
- Migrate the 11 `lp.merge`, 13 align and 5 `_term` call sites.
  - Examples: `carrier/expressions/nodal_net_supply.py`,
    `conversion_technology/constraints/carrier_conversion_constraint.py`,
    `technology/constraints/technology_lifetime_constraint.py`,
    `carrier/constraints/nodal_energy_balance_constraint.py`.

### 2.3 `formulation` attribute instead of docstring boilerplate
- New optional `formulation: ClassVar[str]` (raw string, LaTeX) on `GenericExpression` and
  `GenericConstraint`. The class docstring is the one-line `doc`. The method docstring becomes
  optional.
- Write a script (not committed) that moves the `.. math::` block from each `get_*` docstring
  into `formulation = r"..."` (no more `\\`), and removes the "Construct…/Summary/Args/Returns/
  Notation" boilerplate.
- Generate the docs (`docs/files/references/…`, `sets_params_constraints.rst`) from the
  attributes. Then make `formulation` required via the contract test (1.5).
- `formulation` uses the notation placeholders from 2.5 instead of hand-written symbols.
  Doing 2.3 and 2.5 together means each formulation is rewritten only once.

### 2.4 Decision table in the developer guide
- `docs/files/developer_guide/adding_param_variable_constraint.rst` and `constraint_guide.rst`:
  - Rewrite them with the new API and a complete worked example.
  - Add a table "How to restrict where a component exists": relation set vs mask vs
    `should_construct` vs `index_relations`.
  - Add one sentence each on `GenericDomainSet`, `GenericRelationSet` and `GenericIndex`.
  - Include the notation conventions from 2.5.

### 2.5 Consistent mathematical notation (symbols for all quantities, generated formulas)

**Problem today:** each symbol hard-codes its subscripts, and every formulation is hand-written
LaTeX. Both drift from the code and from each other:
- `Demand` has symbol `d_{c,n,t}`, but its indices are carriers, nodes, years and representative
  hours, i.e. `c,n,y,r`.
- `Capacity` has symbol `K_{h,p,y}`; `technology_lifetime_constraint.py` writes `K_{h,q,p,y}`.
- `CapacityEnergy` has symbol `E_{h,n,y}`; `storage_level_max_constraint.py` writes
  `K^{\mathrm{energy}}_{h,n,y}`.
- `nodal_energy_balance_constraint.py` writes `F^{out}`/`F^{in}`; the variables declare
  `F^{\mathrm{conv,out}}`/`F^{\mathrm{conv,in}}`.
- `SetCarriers` and `SetCapacityTypes` both use `c \in \mathcal{C}`.
- Expressions have no symbol at all, so formulas that use them invent one each time.

**Principle:** every symbol is declared **exactly once**, on its component. Subscripts and
"for all" clauses are **generated from `indices`**. Formulations **reference** components
instead of retyping their symbols.

#### Declarations
- **Domain sets and `GenericIndex`:** `index_symbol = "n"` and `set_symbol = r"\mathcal{N}"`
  replace today's combined `symbol = r"n \in \mathcal{N}"`.
  - A subset inherits the index letter of its parent (`subset_of`) unless it sets its own. For
    example, all technology subsets use `h`, with `set_symbol = r"\mathcal{H}^{\mathrm{stor}}"`.
  - Fix the collision: `SetCapacityTypes` gets `q \in \mathcal{Q}` (existing formulas already
    use `q`).
- **Parameters, variables, expressions:** `symbol` is the base symbol **without subscripts**,
  e.g. `symbol = r"F^{\mathrm{imp}}"`, `symbol = r"K"`.
- **Rendering:** a new module `zen_garden/model/notation.py` (inside the package, so tests and
  docs share it) provides:
  - `full_symbol(X, indices=None)` → `F^{\mathrm{imp}}_{c,n,y,r}`. Subscripts come from the
    `index_symbol` of each declared index, or from an explicit override.
  - `domain_clause(indices)` → `\forall c \in \mathcal{C},\ n \in \mathcal{N},\ …`.
  - `render_formulation(component)`: resolves the placeholders below and returns plain LaTeX.

#### Placeholders in `formulation`
Formulations use a small macro syntax in LaTeX style. It reads naturally for people who know LaTeX
and is resolved by `notation.py` before rendering:

| Write | Renders as | Use |
|---|---|---|
| `\sym{capacity}` | `K_{h,p,y}` | Component with its declared indices |
| `\sym[h,p,y-1]{capacity}` | `K_{h,p,y-1}` | Shifted or renamed indices (number of entries must match `indices`) |
| `\sym[]{capacity}` | `K` | Base symbol only, e.g. in text |
| `\idx{set_nodes}` | `n` | Index letter of a set |
| `\set{set_storage_technologies}` | `\mathcal{H}^{\mathrm{stor}}` | Set symbol, e.g. in `\sum_{h \in \set{…}}` |

- Components are referenced by their `name`, which is stable and appears in input and result files.
  - Example: `StorageLevelMaxConstraint.formulation = r"\sym{storage_level} \le \sym[h,n,y]{capacity_energy}"`.
- **Generated around the formulation** by the docs directive:
  - Constraints: `<formulation> \quad \domain_clause(indices)`.
  - Expressions: `\sym{<own name>} := <formulation> \quad \domain_clause(indices)`.
  - The author writes only the mathematical core.

#### Notation conventions (go into the developer guide, ✏️ adjust as needed)
- Variables: upper-case Latin letters (`F` flows, `K` capacities, `S` storage level, `M`
  emissions). Binaries: lower-case `z`.
- Parameters: lower-case Latin or Greek letters (`\eta` efficiencies, `\kappa` specific costs,
  `\pi` prices, `\varepsilon` intensities, `\ell` loads, `L` lifetimes as the existing exception).
- Expressions: upper-case Latin letters, like variables (they are linear in the variables), e.g.
  `C^{\mathrm{capex}}`, `M^{\mathrm{total}}`. Tables show whether a symbol is a variable or an
  expression. 
- Superscripts always in `\mathrm{}`, lower case, comma-separated, from a **fixed list of
  abbreviations** (`in, out, imp, exp, ch, dis, conv, trans, stor, ex, inv, add, max, min, …`).
  Energy-storage variants consistently get superscript `E` (today it is a mix of `E`, `energy` and `{energy}`).

#### Checks (contract test 1.5 and the Sphinx build)
- Index letters are unique among domain sets that are not subsets of each other.
- Full symbols (base plus generated subscripts) are unique across parameters, variables and expressions.
- Every `\sym`/`\idx`/`\set` reference resolves. The number of override entries matches `indices`.
- Superscripts use only words from the abbreviation list.
- Every component that a constraint or expression **reads in code** (recorded by `ModelView`,
  2.1) appears in its formulation, and vice versa. Code and documentation can then no longer drift.
  **Error from the start** for every component that has a `formulation` and a `define(m)` hook.
  Components not yet migrated (old `get_*` hook, no `formulation`) are not checked, because
  there is nothing to compare. Consequence: a PR that migrates a component must also make its
  formulation match the code.
- Sphinx builds with `-W`, so LaTeX errors fail the build.

#### Docs
- Extend `docs/_ext/model_component_table.py`:
  - New kind `expressions`.
  - The symbol column shows `full_symbol`.
  - Sets show `index_symbol \in set_symbol`.
- Extend `docs/_ext/docstring.py`: a new directive (`component_formulation`) renders
  `render_formulation`. It replaces `docstring_method` on `get_constraint`.
- Add an expressions table to `docs/files/zen_garden_in_detail/sets_params_constraints.rst`.

#### Migration
1. Script: split set `symbol` into `index_symbol`/`set_symbol`, and strip the subscripts from
   parameter and variable symbols. Then compare the generated subscripts with the old ones and
   **check every difference by hand**. The differences are exactly the current inconsistencies.
2. Give the 84 expressions a `symbol`, following the conventions.
3. Rewrite the formulations of the 50 constraints and the expressions with placeholders, together
   with 2.3. A script can suggest a placeholder for each known base symbol; a domain expert reviews.

---

## Phase 3: API changes

### 3.1 Set classes in `indices`
- `indices = (SetNodes, SetYears, ...)`, turned into names in `HasIndices.__init_subclass__` (`building_blocks.py`, see 1.2).
  Strings are removed from eligible inputs.
- The same rule applies to the other declarations that name sets: parameters'
  `input_indices` (e.g. `conversion_factor.py`) and mask `indices`.
- Dimension names inside hook code (`.sel(set_technologies=…)`, `.rename(...)`, `.sum("set_…")`)
  stay strings, because xarray requires them. `restrict=True` (2.1) removes most of them.
- Name lookup: `zen_garden/model/registries/set_registry.py:31 set_name` already handles
  `GenericDomainSet` and `GenericIndex`.
- Watch out for circular imports. Set modules must not import variables or constraints.

### 3.2 Simpler variable bounds
- New class attributes `lower: float | None = None` and `upper: float | None = None` for the
  common case. Replaces the 16 `get_bounds` overrides that only return `(0, inf)`
  (e.g. `carrier/variables/flow_import.py`, `storage_technology/variables/storage_level.py`)
  and the 4 `bounds = ...` attributes.
- `get_bounds(m) -> (lower, upper)`, where each is a scalar or a DataArray over some or all of
  the indices, broadcast in `SetRegistry._create_variable_bounds`
  (`registries/set_registry.py:484-524`).
- Remove the forms "callable per index tuple" and "N×2 ndarray". Rewrite
  `technology/variables/capacity.py` and `storage_technology/variables/capacity_energy.py`
  with vectorised xarray code.
- Derive the domain label for the docs (`registries/variable.py:168-179`) from `lower`/`upper`.

### 3.3 Split `GenericParameter`
- `InputParameter` (today's default: `get_input_data`, `load_input_data`, `time_series`,
  `input_name`, `default_value` …) and `DerivedParameter` (a single hook `compute(m)`, no input
  loading). Affects the 6 classes that override `get_parameter_value`, e.g.
  `technology/parameters/existing_capacities.py`, `energy_system/parameters/modeled_year_hours.py`.
- Move the hard-coded index renames in `parameter.py:272-303` onto the set or index classes.
  Example: new attribute `input_index = "set_hours"` on the representative-hours set, and
  `input_index = "set_technologies_existing"` on `SetExistingCapacityIds`.
- Replace the energy-system branch `element_class is type(energy_system)`
  (`parameter.py:156`) with polymorphism or an element attribute.
- Always register a DataArray. `ParameterData.values` gets a type.
-  `default_value` restricted to `0, 1, "inf"`: keep it.

### 3.4 Lazy expressions instead of hand-written `dependencies`
- `ModelView.expr(X)` builds `X` on demand if it hasn't been built yet. The result is cached,
  and cycles are detected with a stack of the components being built.
- Same mechanism for `m.param(X)` on derived parameters and `m.mask(X)`.
- Remove `dependencies` from everything that reads its inputs through `m`: expressions
  (36 declarations today, e.g. `nodal_net_supply.py`), constraints, `DerivedParameter` (3.3)
  and masks (17; today ordered in `registries/mask.py:43-73`).
- `InputParameter` keeps `dependencies`. It is part of the data layer, does not get `m`
  (see 2.1), and the input-data pass needs the order (`constructor.py:142`). Of the 14
  parameter declarations, check which ones end up on `DerivedParameter`.
- `GenericComponent.construction_order` (`component.py:51-103`) then remains only for sets,
  relations and input parameters.

### 3.5 Smaller points
- `GenericMask.get_mask(model_constructor, registry)` becomes `get_mask(m)`.
- Move `SetRegistry.on_off_technologies` (`registries/set_registry.py:526-546`) into a derived
  set or a mask.
- Give `GenericRelationSet.get_combinations` one return type.
- Naming: `name = "constraint_…"` prefix and `…Constraint` class suffix stay as they are. Names
  appear in input and result files, so changing them would break compatibility.

---

## Critical files

- `zen_garden/model/component_types/{component,variable,parameter,expression,constraint,mask,set}.py`, new `building_blocks.py`
- `zen_garden/model/constructor.py`, `zen_garden/model/construction_service.py`
- `zen_garden/model/registries/{set_registry,variable,expression}.py`
- `zen_garden/model/linear_expression.py`, `zen_garden/utils/utils.py` (`align_like`)
- New: `zen_garden/model/model_view.py`, `zen_garden/model/algebra.py`, `zen_garden/model/notation.py`, `tests/unit_tests/test_component_contracts.py`
- `docs/_ext/model_component_table.py`, `docs/_ext/docstring.py`, `docs/files/zen_garden_in_detail/sets_params_constraints.rst`
- Mechanical changes in `zen_garden/elements/*/{constraints,expressions,variables,parameters}/*.py`
- `docs/files/developer_guide/adding_param_variable_constraint.rst`, `constraint_guide.rst`

## Verification

For every phase and every PR:
1. `pytest tests/unit_tests -n auto`: unit and contract tests.
2. `pytest tests/end_to_end -n auto`: end-to-end tests on the test models.
3. **Results stay identical:** before each phase, save results from the current branch (objective
   value, and all variables, constraints and saved expressions of the end-to-end test models) as
   a reference. Afterwards, compare: identical objective (rel. tol 1e-9), identical index sets of
   all variables and constraints, identical number of rows and columns in the LP. Also compare the
   LP file (`lp_model.to_file`) structurally for a small test model.
   - If a constraint fails the strict right-hand-side check (2.2), fix the data or add an
     explicit `align_to`. Do not loosen the rule.
4. **Runtime:** construction time and memory before and after (`config.solver.run_diagnostics`,
   `measure_run_time` in `construction_service.py`), mainly for 3.2 (vectorised bounds) and
   3.4 (lazy build).
5. Build the docs (Sphinx) and check that the generated formulations render.

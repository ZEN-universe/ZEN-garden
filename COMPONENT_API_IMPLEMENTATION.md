# Implementation plan: component API clean-up (ZEN-garden v4)

This file turns the design in [COMPONENT_API_PLAN.md](COMPONENT_API_PLAN.md) into an ordered
list of pull requests. Section numbers like (1.2) refer to that file. The design is the source
of truth for *what* changes; this file says *in which order, in which PR, and how each PR is
checked*.

## Ground rules

- **One PR per row below**, each branched from and merged into `dev--v4.0`. Each PR leaves the
  model working, the tests passing and the results identical (see [Checks per PR](#checks-per-pr)).
- **Mechanical PRs are separate from behaviour PRs.** A script-driven change across many files
  (tuples, symbols, set classes) never comes in the same PR as a logic change, so reviewers can
  check the script instead of every file.
- **Mechanical PRs touch many component files.** Announce them before starting and merge them
  quickly, so that open branches on `dev--v4.0` have few conflicts. Put the migration script in
  the PR description (not in the repo), so others can re-run it on their own branches.
- **Scope limit:** no changes to `own_parameters` or the rest of the `Element` setup (1.4).
- Sizes: S < 1 day, M = 1–3 days, L > 3 days (rough, one developer).

## Overview

| # | PR | Design | Depends on | Size | Changes results? |
|---|---|---|---|---|---|
| 0 | Baseline: result comparison and relation snapshot | Verification | – | M | no |
| 1 | Delete dead code | 1.1 | – | S | no |
| 2 | `building_blocks.py` mixins (unused) | 1.2 | – | M | no |
| 3 | Switch `Generic*` classes to the mixins + tuples | 1.2, 1.4 | 2 | M | no |
| 4 | Empty-set check everywhere | 1.3 | 3 | M | no |
| 5 | Contract test (first version) | 1.5 | 3 | S | no |
| 6 | Explicit relations add to the defaults | 1.6 | 0, 3 | M | must not |
| 7 | Algebra helpers + strict right-hand side | 2.2 | 3 | M | must not |
| 8 | `ModelView` and `define(m)` + 3 pilot components | 2.1 | 4, 7 | L | no |
| 9 | Notation infrastructure (`notation.py`, set symbols) | 2.5 | 3 | L | no |
| 10 | `formulation` attribute and docs directive | 2.3, 2.5 | 8, 9 | M | no |
| 11–17 | Migrate components, one element type per PR | 2.1–2.5 | 10 | M–L each | no |
| 18 | Developer guide | 2.4 | 11–17 | M | no |
| 19 | Set classes in `indices` | 3.1 | 3 | M | no |
| 20 | Simpler variable bounds | 3.2 | 8 | M | no |
| 21 | Split `GenericParameter` | 3.3 | 8 | L | no |
| 22 | Lazy build, remove `dependencies` | 3.4 | 11–17, 21 | L | no |
| 23 | Smaller points | 3.5 | 8 | S–M | no |

PRs on the same row level can run in parallel: after PR 3, the PRs 4, 5, 6, 7, 9 and 19 are
independent of each other.

---

## Phase 0: Baseline

### PR 0: Result comparison and relation snapshot
**Why first:** every later PR claims "results identical". Today the end-to-end tests
(`tests/end_to_end/run_test.py`, `test_variables.yaml`) only compare selected variable values,
which would not catch e.g. extra constraint rows or a component that got denser.

- Add a comparison tool (e.g. `tests/end_to_end/compare_reference.py` or a pytest option) that,
  for every end-to-end test model, stores and compares:
  - objective value (rel. tol 1e-9);
  - for every variable, constraint and saved expression: name and index set;
  - LP size (rows, columns, non-zeros);
  - for one small model: the LP file (`lp_model.to_file`), compared structurally.
- Add the snapshot test of `applied_relations` per component (1.6). It must exist **before**
  PR 3 and PR 6, so those PRs can show the snapshot did not change (PR 3) or changed exactly as
  expected (PR 6).
- Store the reference from the current `dev--v4.0` head. Document how to refresh it.

**Done when:** running the tool against an unchanged branch reports "identical"; deliberately
removing one constraint row makes it fail.

---

## Phase 1: Clean-ups without API changes

### PR 1: Delete dead code (1.1)
- Delete `ModelConstructor.construct_sets/params/vars/expressions/constraints`
  (`constructor.py:114-172`). Before deleting, grep `zen_garden/` and `tests/` once more for callers.
- Delete the `doc` fallback in `constraint.py:37-38` and `expression.py:50-51`.

### PR 2: Mixins in `building_blocks.py` (1.2, part 1)
- Add `zen_garden/model/component_types/building_blocks.py` with `HasIndices`,
  `HasIndexRelations`, `HasMasks`, `HasMaskDefault`, `HasUnit`, `HasSymbol`, following the
  pattern rules in 1.2 (plain classes, `super().__init_subclass__` first, abstract check via
  `cls.__dict__`, messages with `cls.__name__`).
- `HasIndexRelations` already carries `index_relations`, `exclude_relations` and
  `apply_default_relations`. Until PR 6, it still accepts `"auto"` so PR 3 is behaviour-neutral.
- Add `tests/unit_tests/test_building_blocks.py` (list in 1.2). Nothing uses the mixins yet.

### PR 3: Switch the `Generic*` classes to the mixins (1.2, part 2, and 1.4)
Two commits, so reviewers can look at them separately:
1. **Mechanical:** the 19 `indices = [...]` and all `masks = [...]` become tuples (script).
2. **Switch:** `GenericParameter`, `GenericVariable`, `GenericExpression`, `GenericConstraint`
   and `GenericMask` inherit the mixins (class headers in 1.2); delete the copied checks
   (`variable.py:40-104`, `parameter.py:67-118`, `expression.py:46-78`, `constraint.py:33-55`,
   `mask.py:32-48`); move the "no `build` override" rule into `GenericComponent`; change
   `_construct_masks` to `issubclass(component, HasMasks)`.

- Unit tests for each behaviour change listed in 1.2.
- **Check:** relation snapshot from PR 0 unchanged; result comparison identical.

### PR 4: Empty-set check everywhere (1.3)
- Rename `_indices_are_nonempty` → `_index_sets_have_members`; unknown index names raise;
  `GenericIndex` checked against its own members.
- Run it in the shared `build` preamble, also for variables.
- Registries remember *why* a component is missing (skipped because set X is empty), so PR 8 can
  produce the error messages and `default=0`.
- Delete the `should_construct` overrides that only repeat the check. Go through all 47
  overrides by hand; list in the PR description which ones were deleted and why.
- **Risk:** the stricter unknown-name check may surface existing typos. Fix them in this PR.

### PR 5: Contract test, first version (1.5)
- `tests/unit_tests/test_component_contracts.py` with the checks that are possible now: unique
  names, one-line `doc`, `symbol` where required, known indices, mask indices fit.
- The checks for `formulation` and notation are added in PR 9 and PR 10.

### PR 6: Explicit relations add to the defaults (1.6)
- Change `SetRegistry._select_relations` (`registries/set_registry.py:299-342`) to
  `defaults (if apply_default_relations) + index_relations - exclude_relations`; remove `"auto"`.
- `GenericConstraint` sets `apply_default_relations = False`.
- Error when `exclude_relations` names a relation that would not apply anyway.
- Update `ConversionFactor`, `FlowConversionInput`, `FlowConversionOutput`: the declarations stay
  the same, the meaning changes.
- **Check:** the relation snapshot changes **only** for those three components (they gain
  `relation_technology_location`); the result comparison is identical.

### PR 7: Algebra helpers and strict right-hand side (2.2)
- Add `zen_garden/model/algebra.py` with `combine`, `align_to`, `normalize_constant`, with unit
  tests on small linopy models (outer join, missing terms as zero, `_term` constant).
- Use `normalize_constant` in `GenericExpression.build` and `GenericConstraint.build`.
- In `GenericConstraint.build`, align a parameter on the right-hand side to the left-hand side;
  raise when coordinates are missing.
- Migrate the 11 `lp.merge`, 13 align and 5 `_term` call sites **in this PR** only where it is a
  pure replacement; the rest happens in PRs 11–17.
- **Risk:** the strict rule may fail on constraints that silently relied on dropped NaN rows.
  For each failure, fix the data or use an explicit `align_to` (Verification in the design);
  list them in the PR description.
- **Done (deviation):** linopy turns a NaN right-hand side into 0 rather than dropping the row,
  so the strict rule is `align_to(..., fill=None)` instead of a check in `build` (see plan
  2.2). Explicit `fill=0.0`: `TechnologyConstructionTimeConstraint`,
  `StorageEnergyConstructionTimeConstraint` (no pre-horizon additions in year 0). Migrated: 11
  `lp.merge`, 4 `xr.align`, 5 `align_like`, 3 `_term` (plus the one in
  `GenericExpression.build`); `align_like` removed from `zen_garden.utils`. Left for PRs
  11–17: the 4 `lp.merge(..., dim="group")` concatenations in the nodal carrier expressions
  and the inner join in `NodalEnergyBalanceConstraint`.

---

## Phase 2: Additions (old hooks keep working)

### PR 8: `ModelView` and `define(m)` (2.1)
- Add `zen_garden/model/model_view.py`: `ModelView`, `ModelViewProtocol`; methods `var`,
  `param`, `expr`, `mask`, `sets`, `config`, `relation`, `time_steps`; options `restrict=True`
  and `default=0`; error messages; recording of reads.
- Base classes call `define(m)` if present, otherwise the old `get_*` hook.
- Unit tests: each error message, `restrict` (including the ambiguity error), `default=0` only
  for skipped components, recorded reads, `ModelView` satisfies the protocol.
- **Pilot:** migrate three components end to end, to test the API on real code before the mass
  migration: `StorageLevelMaxConstraint`, `TechnologyLifetimeConstraint`, `NodalNetSupply`.
  Adjust the API if the pilot shows problems — this is the cheapest moment.
- **Done.** Findings from the pilot:
  - A fourth pilot, `CapacityGrowthFromExistingCapacityEnergy`, was added because none of the
    three uses `restrict=True`; it replaces two `.sel(...).rename(...)` chains.
  - `StorageLevelMaxConstraint` needed no `restrict`: its `.sel` selected `CapacityEnergy` to
    its own sets (a no-op).
  - Shared helpers (`technology/diffusion.py`, `get_active_vintage_years`) still take the
    constructor. `m.model_constructor` is a documented escape hatch until they take `m`.
  - `define` must be a `@staticmethod`; a concrete component implements exactly one of
    `define` and the legacy hook (`HasDefine` in `building_blocks.py`).
  - `m.expr(X, default=0)` returns the default only for *skipped* expressions; an expression
    that is not built yet still raises (it is a missing `dependencies` entry until 3.4).
  - The `docstring_method` directive also accepts `Class.define`.

### PR 9: Notation infrastructure (2.5)
Two commits:
1. **Mechanical (script):** split set `symbol` into `index_symbol`/`set_symbol`; strip subscripts
   from parameter and variable symbols; `SetCapacityTypes` gets `q \in \mathcal{Q}`. Every
   difference between old and generated subscripts is listed in the PR description and checked
   by hand.
2. **Logic:** `zen_garden/model/notation.py` (`full_symbol`, `domain_clause`,
   `render_formulation` with `\sym`, `\idx`, `\set`); contract checks from 2.5 (unique letters,
   unique full symbols, abbreviation list); docs table extension (`model_component_table.py`).

**Done.** Notes for review:
- The subscript differences are listed in the message of commit "Declare set notation as
  index_symbol/set_symbol".
- Letter rule as implemented: domain sets share a letter only within one subset family (all
  technology subsets use `h`). `SetYears` was declared a subset of `SetYearsEntireHorizon`
  (true; LP unchanged) to resolve the `y` collision. `v` is used by both
  `set_existing_capacity_ids` (domain set) and `set_time_steps_construction` (structural
  index); the plan's rule covers domain sets only, so it stays. An added check makes sure no
  component has the same letter twice in its own indices.
- `ABBREVIATIONS` holds the words in use today. Open for a domain decision: `ex` (per vintage)
  vs `existing` (aggregated per year), e.g. `k^{ex}` (`capacity_existing`) vs `k^{existing}`
  (`existing_capacities`); `existing_capex` uses `k`, `existing_capex_energy` uses `c`;
  `capex_specific_storage` became `\kappa^{cap,stor}` to differ from conversion.
- Sphinx builds without warnings; the expressions table is added.

### PR 10: `formulation` attribute and docs directive (2.3)
- Optional `formulation` on `GenericExpression` and `GenericConstraint`; `component_formulation`
  directive in `docs/_ext/docstring.py`; expressions table in `sets_params_constraints.rst`.
- Contract check "code reads ⇔ formulation references" as an **error** for every component that
  has both `define(m)` and `formulation` (the three pilots from PR 8 must pass).
- Sphinx with `-W`.

**Done.** Notes for review:
- The code⇔formulation check runs in `build` (`model_view.check_reads`), right after
  `define(m)`, instead of in the contract test: only a real build knows what a hook reads. It
  fails every end-to-end test that builds a mismatching component, in both directions.
  Conditional reads (a branch on configuration) will need care in PRs 11–17.
- The contract test checks that every formulation resolves, that expressions with a formulation
  have a symbol, and that `define(m)` implies a formulation (pending list:
  `CapacityGrowthFromExistingCapacityEnergy`, whose diffusion-rate helper still takes the
  constructor).
- Expression symbols chosen for the pilots: a node-level aggregate uses the symbol of the summed
  quantity with the remaining indices (`F^{conv,out}_{c,n,y,r}`); `F^{net}`,
  `F^{trans,in}`, `F^{trans,out}`, `K^{surv}`.

### PRs 11–17: Migrate the components, one element type per PR
Per component: `get_*` → `define(m)`; docstring maths → `formulation` with placeholders; drop
the boilerplate docstring; use `combine` / `restrict=True` / `default=0` instead of manual
xarray code; give expressions a `symbol`.

| PR | Element type | Constraints | Expressions |
|---|---|---|---|
| 11 | `retrofitting_technology` (smallest, good first batch) | 1 | 2 |
| 12 | `transport_technology` | 1 | 3 |
| 13 | `conversion_technology` | 3 | 3 |
| 14 | `carrier` | 6 | 16 |
| 15 | `energy_system` (includes the objective expressions) | 4 | 10 |
| 16 | `technology` | 16 | 26 |
| 17 | `storage_technology` | 19 | 24 |

- A semi-automatic script proposes the `formulation` from the old `.. math::` block; a domain
  expert reviews each formula (2.5 Migration).
- PRs 16 and 17 are large; split them further (e.g. capacity/investment vs operation) if review
  becomes hard.
- After PR 17: make `formulation` required in the contract test and remove the old `get_*`
  dispatch from the base classes.

### PR 18: Developer guide (2.4)
- Rewrite `adding_param_variable_constraint.rst` and `constraint_guide.rst` with the final API:
  worked example, decision table "how to restrict where a component exists", notation
  conventions. Written last, so it documents what exists.

---

## Phase 3: API changes

### PR 19: Set classes in `indices` (3.1)
- Mechanical script: strings → set classes in `indices`, mask `indices` and `input_indices`.
  Then `HasIndices` rejects strings.
- Can run any time after PR 3. Doing it **before** PRs 11–17 means the migration batches already
  see the final declaration style; doing it after avoids conflicts with them. ✏️ Choose when
  scheduling.
- **Risk:** circular imports. Set modules must not import variables or constraints; the PR runs
  an import of every element module in a fresh interpreter as a test.

### PR 20: Simpler variable bounds (3.2)
- `lower`/`upper` class attributes; `get_bounds(m)` returning scalars or DataArrays; vectorised
  rewrites of `capacity.py` and `capacity_energy.py`; remove the per-index callable and N×2 forms.
- **Check:** runtime and memory before/after (Verification 4).

### PR 21: Split `GenericParameter` (3.3)
- `InputParameter` and `DerivedParameter.compute(m)`; move the hard-coded index renames onto the
  set classes (`input_index`); replace the energy-system branch.

### PR 22: Lazy build and removal of `dependencies` (3.4)
- `m.expr`/`m.param`/`m.mask` build on demand with caching and cycle detection.
- Remove `dependencies` from expressions, constraints, derived parameters and masks;
  `InputParameter` keeps it.
- **Check:** runtime before/after; build order no longer matters (test: shuffle the component
  lists and compare results).

### PR 23: Smaller points (3.5)
- `get_mask(m)`, `on_off_technologies` into a derived set or mask, one return type for
  `get_combinations`.

---

## Checks per PR

Every PR, in this order:
1. `pytest tests/unit_tests -n auto`
2. `pytest tests/end_to_end -n auto`
3. Result comparison against the PR 0 reference: identical, unless the table above says
   otherwise and the PR description explains the difference.
4. Relation snapshot: unchanged, unless the PR is PR 6.
5. If the PR touches docs or formulations: Sphinx build with `-W`.
6. PRs 7, 20, 22: construction time and memory before/after.

## Open points before starting

- ✏️ Notation conventions in 2.5 (letters, abbreviation list): needs one review by a domain expert
  before PR 9.
- ✏️ When to do PR 19 (set classes): before or after the migration batches.
- ✏️ Who reviews the formulations in PRs 11–17.

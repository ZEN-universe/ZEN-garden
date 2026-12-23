"""Contract test: every model component follows the declaration rules.

The mixins in ``component/building_blocks.py`` check each class on its
own when it is defined. This test checks the rules that need the whole model:
unique names, known indices and masks that fit the components using them.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

import zen_garden
from zen_garden.model.component.building_blocks import (
    HasIndices,
    HasMasks,
    HasSymbol,
    is_abstract_component,
)
from zen_garden.model.component.component import GenericComponent
from zen_garden.model.component.constraint.constraint import GenericConstraint
from zen_garden.model.component.expression.expression import GenericExpression
from zen_garden.model.component.index import STRUCTURAL_INDICES
from zen_garden.model.component.mask.mask import GenericMask
from zen_garden.model.component.parameter.parameter import GenericParameter
from zen_garden.model.component.set.set import GenericDomainSet, GenericRelationSet
from zen_garden.model.component.variable.variable import GenericVariable
from zen_garden.model.element import ELEMENT_TYPE_CLASSES, EnergySystem
from zen_garden.utils import notation
from zen_garden.utils.notation import Notation

ELEMENT_CLASSES: tuple[type, ...] = (EnergySystem, *ELEMENT_TYPE_CLASSES.values())
KINDS = {
    "sets": "own_sets",
    "parameters": "own_parameters",
    "variables": "variables",
    "expressions": "expressions",
    "constraints": "constraints",
}


def _components(kind: str) -> list[type[GenericComponent]]:
    """Return the components of one kind declared on any element class."""
    attribute = KINDS[kind]
    found: dict[type, None] = {}
    for element_class in ELEMENT_CLASSES:
        for component in element_class.__dict__.get(attribute, ()):
            found[component] = None
    return list(found)


def _masks() -> list[type[GenericMask]]:
    """Return every mask used by a component and every mask of the package.

    Masks that only other masks read (``m.mask(X)``) are found as subclasses.
    """
    found: dict[type[GenericMask], None] = {
        mask: None
        for kind in ("variables", "expressions", "constraints")
        for component in _components(kind)
        if issubclass(component, HasMasks)
        for mask in component.masks
    }
    pending: list[type[GenericMask]] = list(GenericMask.__subclasses__())
    while pending:
        mask = pending.pop()
        pending.extend(mask.__subclasses__())
        if (
            mask.__module__.startswith("zen_garden.")
            and not is_abstract_component(mask)
            and mask not in found
        ):
            found[mask] = None
    return list(found)


def _all_components() -> list[type[GenericComponent]]:
    return [component for kind in KINDS for component in _components(kind)] + _masks()


DOMAIN_SETS = {
    component.name: component
    for component in _components("sets")
    if issubclass(component, GenericDomainSet)
}
STRUCTURAL_NAMES = {index.name for index in STRUCTURAL_INDICES}


def _ancestors(set_name: str) -> list[str]:
    """Return the names of a set and all sets it is a subset of."""
    names = [set_name]
    declaration = DOMAIN_SETS.get(set_name)
    while declaration is not None and declaration.subset_of is not None:
        declaration = declaration.subset_of
        names.append(declaration.name)
    return names


def _id(component: type) -> str:
    return component.__name__


def test_element_classes_declare_components():
    for kind in KINDS:
        assert _components(kind), f"no {kind} found on the element classes"
    assert _masks()


@pytest.mark.parametrize(
    ("kind", "generic"),
    [
        ("sets", (GenericDomainSet, GenericRelationSet)),
        ("parameters", GenericParameter),
        ("variables", GenericVariable),
        ("expressions", GenericExpression),
        ("constraints", GenericConstraint),
    ],
)
def test_components_have_the_right_type_and_unique_names(kind, generic):
    components = _components(kind)
    wrong_type = [_id(c) for c in components if not issubclass(c, generic)]
    assert not wrong_type, f"{kind} of the wrong type: {wrong_type}"
    names: dict[str, str] = {}
    duplicates = []
    for component in components:
        if component.name in names:
            duplicates.append((component.name, names[component.name], _id(component)))
        names[component.name] = _id(component)
    assert not duplicates, f"duplicate {kind} names: {duplicates}"


def test_mask_names_are_unique():
    names = [mask.name for mask in _masks()]
    assert len(names) == len(set(names))


@pytest.mark.parametrize("component", _all_components(), ids=_id)
def test_doc_is_a_single_line(component):
    assert component.doc.strip()
    assert "\n" not in component.doc, f"{_id(component)}.doc spans several lines"


@pytest.mark.parametrize(
    "component",
    [
        component
        for kind in ("parameters", "variables", "expressions")
        for component in _components(kind)
    ]
    + list(DOMAIN_SETS.values()),
    ids=_id,
)
def test_symbol_is_declared(component):
    assert isinstance(component.symbol, str) and component.symbol.strip()


@pytest.mark.parametrize(
    "component",
    [c for c in _all_components() if hasattr(c, "indices")],
    ids=_id,
)
def test_indices_are_known_sets(component):
    unknown = [
        index
        for index in component.indices
        if index not in DOMAIN_SETS and index not in STRUCTURAL_NAMES
    ]
    assert not unknown, f"{_id(component)} uses unknown indices {unknown}"


def test_components_declare_indices_as_set_classes():
    """Components in zen_garden name their indices by set class, not string."""
    package = Path(zen_garden.__file__).parent
    offenders = []
    for path in sorted(package.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8-sig"))
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Assign)
                and any(
                    isinstance(target, ast.Name) and target.id == "indices"
                    for target in node.targets
                )
                and isinstance(node.value, ast.Tuple)
                and any(
                    isinstance(entry, ast.Constant) and isinstance(entry.value, str)
                    for entry in node.value.elts
                )
            ):
                offenders.append(f"{path.relative_to(package)}:{node.lineno}")
    assert not offenders, f"indices declared as strings: {offenders}"


@pytest.mark.parametrize(
    "component",
    [
        component
        for kind in ("variables", "expressions", "constraints")
        for component in _components(kind)
        if issubclass(component, HasMasks) and component.masks
    ],
    ids=_id,
)
def test_masks_fit_the_component_indices(component):
    """Each mask dimension is a component index or a parent set of one."""
    reachable = {
        ancestor for index in component.indices for ancestor in _ancestors(index)
    }
    for mask in component.masks:
        misfits = [index for index in mask.indices if index not in reachable]
        assert not misfits, (
            f"{_id(component)} uses mask {_id(mask)} with dimensions {misfits} "
            f"that do not fit its indices {component.indices}"
        )


def test_symbol_mixin_covers_parameters_and_variables():
    assert issubclass(GenericParameter, HasSymbol)
    assert issubclass(GenericVariable, HasSymbol)


# Notation (plan 2.5) ---------------------------------------------------------

NOTATION = Notation.for_model(ELEMENT_CLASSES)

SYMBOLIC = [
    component
    for kind in ("parameters", "variables", "expressions")
    for component in _components(kind)
]


def _related(first: str, second: str) -> bool:
    """Return whether two sets belong to one subset family (common ancestor)."""
    return bool(set(_ancestors(first)) & set(_ancestors(second)))


def test_index_letters_are_unique_among_unrelated_domain_sets():
    """Two domain sets share a letter only within one subset family.

    For example, all technology subsets use ``h``.
    """
    clashes = [
        (first.name, second.name, first.index_symbol)
        for first in DOMAIN_SETS.values()
        for second in DOMAIN_SETS.values()
        if first.name < second.name
        and first.index_symbol == second.index_symbol
        and not _related(first.name, second.name)
    ]
    assert not clashes, f"domain sets share an index letter: {clashes}"


@pytest.mark.parametrize(
    "component",
    [c for c in _all_components() if getattr(c, "indices", ())],
    ids=_id,
)
def test_indices_of_a_component_have_distinct_letters(component):
    letters = NOTATION.subscripts(component.indices)
    assert len(set(letters)) == len(
        letters
    ), f"{_id(component)} would render the subscripts {letters}"


@pytest.mark.parametrize(
    "component",
    [c for c in SYMBOLIC if issubclass(c, HasIndices) and c.indices],
    ids=_id,
)
def test_symbols_of_indexed_components_have_no_subscript(component):
    """Subscripts are generated from ``indices``; the symbol is the base only."""
    _, subscript = notation.split_subscript(component.symbol)
    assert subscript is None, (
        f"{_id(component)}.symbol ends with the subscript {subscript!r}; "
        "declare the base symbol only"
    )


def test_full_symbols_are_unique():
    owners: dict[str, list[str]] = {}
    for component in SYMBOLIC:
        owners.setdefault(NOTATION.full_symbol(component), []).append(component.name)
    duplicates = {symbol: names for symbol, names in owners.items() if len(names) > 1}
    assert not duplicates, f"components share a symbol: {duplicates}"


FORMULATED = [
    component
    for kind in ("expressions", "constraints")
    for component in _components(kind)
]


@pytest.mark.parametrize("component", FORMULATED, ids=_id)
def test_formulations_resolve(component):
    """Every placeholder resolves and subscript counts match the indices."""
    assert NOTATION.render_formulation(component)


@pytest.mark.parametrize("component", SYMBOLIC, ids=_id)
def test_superscripts_use_listed_abbreviations(component):
    unknown = [
        word
        for word in notation.superscript_words(component.symbol)
        if word not in notation.ABBREVIATIONS
    ]
    assert not unknown, (
        f"{_id(component)} uses superscript words {unknown} that are not in "
        "notation.ABBREVIATIONS"
    )

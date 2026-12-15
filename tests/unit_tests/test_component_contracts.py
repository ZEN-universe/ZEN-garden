"""Contract test: every model component follows the declaration rules.

The mixins in ``component_types/building_blocks.py`` check each class on its
own when it is defined. This test checks the rules that need the whole model:
unique names, known indices and masks that fit the components using them.
"""

from __future__ import annotations

import pytest

from zen_garden.elements import ELEMENT_TYPE_CLASSES, EnergySystem
from zen_garden.model.component_types.building_blocks import HasMasks, HasSymbol
from zen_garden.model.component_types.component import GenericComponent
from zen_garden.model.component_types.constraint import GenericConstraint
from zen_garden.model.component_types.expression import GenericExpression
from zen_garden.model.component_types.index import STRUCTURAL_INDICES
from zen_garden.model.component_types.mask import GenericMask
from zen_garden.model.component_types.parameter import GenericParameter
from zen_garden.model.component_types.set import GenericDomainSet, GenericRelationSet
from zen_garden.model.component_types.variable import GenericVariable

ELEMENT_CLASSES = (EnergySystem, *ELEMENT_TYPE_CLASSES.values())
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
    """Return every mask used by a component, including mask dependencies."""
    found: dict[type[GenericMask], None] = {}
    pending = [
        mask
        for kind in ("variables", "expressions", "constraints")
        for component in _components(kind)
        if issubclass(component, HasMasks)
        for mask in component.masks
    ]
    while pending:
        mask = pending.pop()
        if mask not in found:
            found[mask] = None
            pending.extend(mask.dependencies)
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


# Components whose ``doc`` still embeds the mathematical formulation. The maths
# moves to the ``formulation`` attribute; remove a name once it is migrated.
DOCS_WITH_FORMULATION = frozenset(
    {
        "CapacityPrevious",
        "CapacityPreviousEnergy",
        "CarbonEmissionsAnnual",
        "CarbonEmissionsAnnualLimitConstraint",
        "CarbonEmissionsBudgetConstraint",
        "CarbonEmissionsCarrier",
        "CarbonEmissionsCarrierTotal",
        "CarbonEmissionsCumulative",
        "CarbonEmissionsTechnology",
        "CarbonEmissionsTechnologyTotal",
        "CostCapexOvernight",
        "CostCapexOvernightEnergy",
        "CostCapexYearly",
        "CostCapexYearlyEnergy",
        "CostCapexYearlyTotal",
        "CostCarbonEmissionsTotal",
        "CostCarrier",
        "CostCarrierTotal",
        "CostOpexVariable",
        "CostOpexYearly",
        "CostOpexYearlyTotal",
        "CostShedDemand",
        "CostTotal",
        "FlowTransportLoss",
        "NetPresentCost",
        "StorageEnergyDiffusionLimitLocationConstraint",
        "StorageEnergyDiffusionLimitTotalConstraint",
        "StorageEnergyLifetimePreviousConstraint",
        "TechnologyLifetimePreviousConstraint",
        "TotalCarbonEmissions",
        "TotalCost",
    }
)


@pytest.mark.parametrize("component", _all_components(), ids=_id)
def test_doc_is_a_single_line(component):
    assert component.doc.strip()
    if _id(component) in DOCS_WITH_FORMULATION:
        pytest.skip("doc still embeds the formulation (to be migrated)")
    assert "\n" not in component.doc, f"{_id(component)}.doc spans several lines"


def test_pending_doc_migrations_are_still_pending():
    """Keep DOCS_WITH_FORMULATION free of components that are already migrated."""
    multi_line = {_id(c) for c in _all_components() if "\n" in c.doc}
    assert DOCS_WITH_FORMULATION <= multi_line, sorted(
        DOCS_WITH_FORMULATION - multi_line
    )


@pytest.mark.parametrize(
    "component",
    [
        component
        for kind in ("parameters", "variables")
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


@pytest.mark.parametrize(
    "component",
    [
        component
        for kind in ("variables", "expressions", "constraints")
        for component in _components(kind)
        if component.masks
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

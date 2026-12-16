"""Tests for canonical ZEN domain and relation representations."""

from types import SimpleNamespace
from unittest.mock import MagicMock

import pandas as pd
import pytest

from zen_garden.model.component_types.set import GenericDomainSet, GenericRelationSet
from zen_garden.model.construction_service import ModelConstructionService
from zen_garden.model.registries.set import DomainSet, RelationSet
from zen_garden.model.registries.set_registry import SetRegistry

BUILD_ORDER: list[str] = []


class SetLocations(GenericDomainSet):
    name = "set_test_locations"
    index_symbol = "l"
    set_symbol = r"\mathcal{L}"
    doc = "Test locations."

    @classmethod
    def get_data(cls, model_constructor):
        BUILD_ORDER.append(cls.name)
        return ["node_a", "node_b", "edge_a_b"]


class SetNodes(GenericDomainSet):
    name = "set_test_nodes"
    index_symbol = "n"
    set_symbol = r"\mathcal{N}"
    doc = "Test nodes."
    subset_of = SetLocations
    dependencies = (SetLocations,)

    @classmethod
    def get_data(cls, model_constructor):
        BUILD_ORDER.append(cls.name)
        return ["node_a", "node_b"]


class SetSpecialNodes(GenericDomainSet):
    name = "set_test_special_nodes"
    index_symbol = "n_s"
    set_symbol = r"\mathcal{N_S}"
    doc = "Test special nodes."
    subset_of = SetNodes

    @classmethod
    def get_data(cls, model_constructor):
        return ["node_b"]


class SetCarriers(GenericDomainSet):
    name = "set_test_carriers"
    index_symbol = "c"
    set_symbol = r"\mathcal{C}"
    doc = "Test carriers."

    @classmethod
    def get_data(cls, model_constructor):
        BUILD_ORDER.append(cls.name)
        return ["gas", "power"]


class RelationLocationCarrier(GenericRelationSet):
    name = "relation_test_location_carrier"
    doc = "Allowed test location and carrier pairs."
    dimensions = (SetLocations, SetCarriers)

    @classmethod
    def get_combinations(cls, model_constructor):
        BUILD_ORDER.append(cls.name)
        return [
            ("node_a", "gas"),
            ("node_b", "power"),
            ("edge_a_b", "gas"),
        ]


class RelationNodeCarrier(GenericRelationSet):
    name = "relation_test_node_carrier"
    doc = "Alternative test node and carrier pairs."
    dimensions = (SetNodes, SetCarriers)

    @classmethod
    def get_combinations(cls, model_constructor):
        return [("node_a", "gas")]


class SetInvalidMapping(GenericDomainSet):
    name = "set_test_invalid_mapping"
    index_symbol = "x"
    set_symbol = r"\mathcal{X}"
    doc = "Invalid mapping-backed domain."

    @classmethod
    def get_data(cls, model_constructor):
        return {"node_a": ["gas"]}


class DuplicateDomain(GenericDomainSet):
    name = "duplicate_test_set"
    index_symbol = "d"
    set_symbol = r"\mathcal{D}"
    doc = "Duplicate test domain."

    @classmethod
    def get_data(cls, model_constructor):
        return []


class DuplicateRelation(GenericRelationSet):
    name = "duplicate_test_set"
    doc = "Duplicate test relation."
    dimensions = (SetLocations, SetCarriers)

    @classmethod
    def get_combinations(cls, model_constructor):
        return []


def make_registry() -> SetRegistry:
    """Return an isolated canonical set registry for unit tests."""
    return SetRegistry(MagicMock(), MagicMock())


def make_constructor(registry: SetRegistry, declarations):
    """Return the minimal constructor surface used by set declarations."""
    return SimpleNamespace(
        sets=declarations,
        optimization_model=SimpleNamespace(sets=registry),
    )


def test_domain_set_exposes_ordered_canonical_members():
    domain = DomainSet("set_nodes", ["CH", "DE"])

    assert isinstance(domain.members, pd.Index)
    assert domain.members.name == "set_nodes"
    assert list(domain) == ["CH", "DE"]
    assert list(domain.coordinate_values) == ["CH", "DE"]
    assert domain[0] == "CH"


def test_domain_set_rejects_duplicate_members():
    with pytest.raises(ValueError, match="duplicate members"):
        DomainSet("set_nodes", ["CH", "DE", "CH"])


def test_relation_set_normalizes_mapping_and_supports_named_projection():
    relation = RelationSet(
        "relation_technology_input_carrier",
        ("set_conversion_technologies", "set_input_carriers"),
        {
            "boiler": ["gas", "heat"],
            "heat_pump": ["electricity", "heat"],
        },
    )

    assert isinstance(relation.combinations, pd.MultiIndex)
    assert relation.combinations.names == [
        "set_conversion_technologies",
        "set_input_carriers",
    ]
    assert list(
        relation.project("set_input_carriers", set_conversion_technologies="boiler")
    ) == ["gas", "heat"]
    assert list(
        relation.project("set_conversion_technologies", set_input_carriers="heat")
    ) == ["boiler", "heat_pump"]


def test_mixed_own_sets_build_domains_before_relations_in_dependency_order():
    registry = make_registry()
    constructor = make_constructor(
        registry,
        [RelationLocationCarrier, SetNodes, SetCarriers, SetLocations],
    )
    service = object.__new__(ModelConstructionService)
    service.model_schema = MagicMock()
    service.model_schema.config.solver.run_diagnostics = False
    service.optimization_model = constructor.optimization_model
    service._model_constructors = [constructor]
    BUILD_ORDER.clear()

    service._construct_sets()

    assert BUILD_ORDER == [
        SetCarriers.name,
        SetLocations.name,
        SetNodes.name,
        RelationLocationCarrier.name,
    ]
    assert list(registry.sets) == [
        SetCarriers.name,
        SetLocations.name,
        SetNodes.name,
    ]
    assert list(registry.relations) == [RelationLocationCarrier.name]


def test_mixed_own_sets_reject_duplicate_names_across_declaration_types():
    registry = make_registry()
    constructor = make_constructor(registry, [DuplicateDomain, DuplicateRelation])
    service = object.__new__(ModelConstructionService)
    service._model_constructors = [constructor]

    with pytest.raises(ValueError, match="Multiple set specifications"):
        service._set_declarations()


def test_domain_declaration_rejects_mapping_data():
    registry = make_registry()
    constructor = make_constructor(registry, [SetInvalidMapping])

    with pytest.raises(TypeError, match="use a GenericRelationSet"):
        SetInvalidMapping.build(constructor)


def test_subset_aware_resolution_filters_parent_relation_transitively():
    registry = make_registry()
    constructor = make_constructor(registry, [])
    for declaration in (SetLocations, SetNodes, SetSpecialNodes, SetCarriers):
        declaration.build(constructor)
    registry.validate_subsets()
    RelationLocationCarrier.build(constructor)

    resolved = registry.resolve_indices(
        (SetSpecialNodes.name, SetCarriers.name),
        index_relations=(RelationLocationCarrier,),
    )

    assert resolved.combinations.tolist() == [("node_b", "power")]
    assert registry.project_relation(
        RelationLocationCarrier,
        SetCarriers,
        set_test_special_nodes="node_b",
    ).tolist() == ["power"]
    mask = registry.relation_mask(
        RelationLocationCarrier,
        (SetSpecialNodes, SetCarriers),
    )
    assert bool(mask.sel(set_test_special_nodes="node_b", set_test_carriers="power"))


def test_empty_relation_resolves_to_an_empty_structural_index():
    registry = make_registry()
    registry.add_domain(DomainSet(SetLocations.name, ["node_a"]))
    registry.add_domain(DomainSet(SetCarriers.name, ["gas"]))
    registry.add_relation(
        RelationSet(
            RelationLocationCarrier.name,
            (SetLocations.name, SetCarriers.name),
            [],
        )
    )

    resolved = registry.resolve_indices(
        (SetLocations.name, SetCarriers.name),
        index_relations=(RelationLocationCarrier,),
    )

    assert resolved.combinations.empty
    assert not bool(resolved.structural_mask.any())


def test_subset_validation_rejects_missing_parents_members_and_cycles():
    registry = make_registry()
    registry.add_domain(DomainSet("child", ["outside"]))
    registry.subset_parents["child"] = "missing"
    with pytest.raises(KeyError, match="Unknown subset parent"):
        registry.validate_subsets()

    registry.add_domain(DomainSet("parent", ["inside"]))
    registry.subset_parents["child"] = "parent"
    with pytest.raises(ValueError, match="outside parent"):
        registry.validate_subsets()

    registry.sets["child"] = DomainSet("child", ["inside"])
    registry.subset_parents["parent"] = "child"
    with pytest.raises(ValueError, match="Cyclic domain subset"):
        registry.validate_subsets()


def test_auto_resolution_rejects_ambiguous_parent_and_subset_relations():
    registry = make_registry()
    constructor = make_constructor(registry, [])
    for declaration in (SetLocations, SetNodes, SetCarriers):
        declaration.build(constructor)
    registry.validate_subsets()
    RelationLocationCarrier.build(constructor)
    RelationNodeCarrier.build(constructor)

    with pytest.raises(ValueError, match="Ambiguous default index relations"):
        registry.resolve_indices((SetNodes.name, SetCarriers.name))


def make_relation_registry(*, node_carrier_default: bool) -> SetRegistry:
    """Return a registry with locations, carriers and a second relation."""
    registry = make_registry()
    registry.add_domain(DomainSet(SetLocations.name, ["node_a", "node_b"]))
    registry.add_domain(DomainSet(SetCarriers.name, ["gas", "power"]))
    registry.add_relation(
        RelationSet(
            RelationLocationCarrier.name,
            (SetLocations.name, SetCarriers.name),
            [("node_a", "gas"), ("node_b", "power"), ("node_b", "gas")],
        )
    )
    registry.add_relation(
        RelationSet(
            RelationNodeCarrier.name,
            (SetLocations.name, SetCarriers.name),
            [("node_a", "gas"), ("node_b", "gas")],
            apply_by_default=node_carrier_default,
        )
    )
    return registry


def test_explicit_relations_add_to_the_default_relations():
    registry = make_relation_registry(node_carrier_default=False)
    dimensions = (SetLocations.name, SetCarriers.name)

    default = registry.resolve_indices(dimensions)
    added = registry.resolve_indices(dimensions, index_relations=(RelationNodeCarrier,))
    only_explicit = registry.resolve_indices(
        dimensions,
        index_relations=(RelationNodeCarrier,),
        apply_default_relations=False,
    )

    assert default.applied_relations == (RelationLocationCarrier.name,)
    assert added.applied_relations == (
        RelationLocationCarrier.name,
        RelationNodeCarrier.name,
    )
    assert added.combinations.tolist() == [("node_a", "gas"), ("node_b", "gas")]
    assert only_explicit.applied_relations == (RelationNodeCarrier.name,)


def test_explicitly_listing_a_default_relation_applies_it_once():
    registry = make_relation_registry(node_carrier_default=False)

    resolved = registry.resolve_indices(
        (SetLocations.name, SetCarriers.name),
        index_relations=(RelationLocationCarrier,),
    )

    assert resolved.applied_relations == (RelationLocationCarrier.name,)


def test_exclude_relations_removes_a_default_and_resolves_ambiguity():
    registry = make_relation_registry(node_carrier_default=True)
    dimensions = (SetLocations.name, SetCarriers.name)
    with pytest.raises(ValueError, match="Ambiguous default index relations"):
        registry.resolve_indices(dimensions)

    resolved = registry.resolve_indices(
        dimensions, exclude_relations=(RelationLocationCarrier,)
    )

    assert resolved.applied_relations == (RelationNodeCarrier.name,)


def test_exclude_relations_must_name_an_applicable_default():
    registry = make_relation_registry(node_carrier_default=False)
    dimensions = (SetLocations.name, SetCarriers.name)

    with pytest.raises(ValueError, match="are not default relations"):
        registry.resolve_indices(dimensions, exclude_relations=(RelationNodeCarrier,))
    with pytest.raises(ValueError, match="requires apply_default_relations"):
        registry.resolve_indices(
            dimensions,
            exclude_relations=(RelationLocationCarrier,),
            apply_default_relations=False,
        )


def test_relation_sequences_must_not_be_strings():
    registry = make_relation_registry(node_carrier_default=False)

    with pytest.raises(ValueError, match="must be sequences"):
        registry.resolve_indices(
            (SetLocations.name, SetCarriers.name), index_relations="auto"
        )


def test_relation_combinations_are_tuples_and_pairs_converts_mappings():
    assert GenericRelationSet.pairs({"node_a": ["gas", "power"], "node_b": []}) == [
        ("node_a", "gas"),
        ("node_a", "power"),
    ]
    assert RelationNodeCarrier._checked_combinations(None) == [("node_a", "gas")]


@pytest.mark.parametrize(
    "combinations, error, message",
    [
        ({"node_a": ["gas"]}, TypeError, "cls.pairs"),
        ([("node_a",)], ValueError, "2 entries"),
    ],
)
def test_relation_combinations_reject_mappings_and_wrong_arity(
    monkeypatch, combinations, error, message
):
    monkeypatch.setattr(
        RelationNodeCarrier,
        "get_combinations",
        classmethod(lambda cls, model_constructor: combinations),
    )
    with pytest.raises(error, match=message):
        RelationNodeCarrier._checked_combinations(None)

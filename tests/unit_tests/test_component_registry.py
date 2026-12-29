"""Tests for the component registry and the ``add_*`` methods of the schema."""

import copy

import pytest

from zen_garden import ModelSchema
from zen_garden.config import Config
from zen_garden.model.component.expression.retrofitting_technology import (
    RETROFITTING_TECHNOLOGY_EXPRESSIONS,
)
from zen_garden.model.component.parameter.parameter import (
    DerivedParameter,
    InputParameter,
)
from zen_garden.model.component.parameter.technology import TECHNOLOGY_PARAMETERS
from zen_garden.model.component.set.energy_system import (
    SetCarriers,
    SetNodes,
    SetTechnologies,
)
from zen_garden.model.component.set.technology import (
    SetConversionTechnologies,
    SetRetrofittingTechnologies,
    SetStorageTechnologies,
)
from zen_garden.model.component.set.technology.set_on_off_technologies import (
    SetOnOffTechnologies,
)
from zen_garden.model.component.variable.variable import GenericVariable
from zen_garden.model.component_registry import (
    ELEMENT_SETS,
    ENERGY_SYSTEM,
    ComponentRegistry,
    default_owner,
)
from zen_garden.model.element import (
    ELEMENT_TYPE_CLASSES,
    Carrier,
    EnergySystem,
    RetrofittingTechnology,
    StorageTechnology,
    Technology,
)


def _component(base: type, indices: tuple, name: str = "new", **body) -> type:
    return type(
        f"_{name}",
        (base,),
        {
            "name": name,
            "doc": "Test.",
            "symbol": "p",
            "indices": indices,
            "unit_category": {},
            **body,
        },
    )


@pytest.fixture
def schema() -> ModelSchema:
    return ModelSchema(Config())


def test_element_sets_match_the_element_classes():
    """Their names are also the folder names in the input data."""
    assert [s.name for s in ELEMENT_SETS] == [
        element_class.label for element_class in ELEMENT_TYPE_CLASSES.values()
    ]
    assert EnergySystem.label == ENERGY_SYSTEM


def test_default_owner_is_right_for_all_built_in_parameters_and_variables(schema):
    for component in (*schema.parameters, *schema.variables):
        assert default_owner(component) == schema.components.owner_of(component)


def test_built_in_components_belong_to_the_type_they_are_listed_for(schema):
    """The first index of the retrofitting expressions is another element type."""
    for expression in RETROFITTING_TECHNOLOGY_EXPRESSIONS:
        assert schema.components.owner_of(expression) is SetRetrofittingTechnologies


@pytest.mark.parametrize(
    ("indices", "owner"),
    [
        ((), ENERGY_SYSTEM),
        ((SetNodes,), ENERGY_SYSTEM),
        ((SetCarriers, SetNodes), SetCarriers),
        ((SetStorageTechnologies, SetNodes), SetStorageTechnologies),
        ((SetOnOffTechnologies,), SetTechnologies),
        # Deprecated, but used by existing plugins.
        (("set_nodes",), ENERGY_SYSTEM),
        (("set_technologies",), SetTechnologies),
    ],
)
def test_default_owner_is_the_element_type_of_the_first_index(indices, owner):
    assert default_owner(_component(GenericVariable, indices)) == owner


def test_added_parameter_reaches_the_subtypes_of_its_owner(schema):
    parameter = _component(InputParameter, (SetConversionTechnologies,))

    schema.add_parameter(parameter)

    assert parameter in schema.parameters_of(RetrofittingTechnology)
    for element_class in (Technology, StorageTechnology, Carrier, EnergySystem):
        assert parameter not in schema.parameters_of(element_class)


def test_adding_a_component_changes_no_other_schema(schema):
    built_in = list(TECHNOLOGY_PARAMETERS)
    copied = copy.deepcopy(schema)
    parameter = _component(InputParameter, (SetTechnologies,))

    copied.add_parameter(parameter)

    assert parameter in copied.parameters
    assert parameter not in schema.parameters
    assert parameter not in ModelSchema(Config()).parameters
    assert built_in == TECHNOLOGY_PARAMETERS


def test_owner_can_be_given_explicitly(schema):
    variable = _component(GenericVariable, (SetConversionTechnologies,))
    schema.add_variable(variable, owner=SetRetrofittingTechnologies)
    assert schema.components.owner_of(variable) is SetRetrofittingTechnologies

    parameter = _component(InputParameter, (SetNodes, SetTechnologies))
    schema.add_parameter(parameter, owner=ENERGY_SYSTEM)
    assert schema.components.owner_of(parameter) == ENERGY_SYSTEM


def test_input_parameter_with_an_element_index_that_is_not_first_is_rejected(schema):
    indices = (SetNodes, SetTechnologies)

    with pytest.raises(ValueError, match="declare SetTechnologies as the first index"):
        schema.add_parameter(_component(InputParameter, indices))
    with pytest.raises(ValueError, match="must be its first index"):
        schema.add_parameter(_component(InputParameter, indices), owner=SetTechnologies)
    # A derived parameter reads no input data, so the order does not matter.
    schema.add_parameter(
        _component(DerivedParameter, indices, compute=staticmethod(lambda m: 0.0))
    )


def test_duplicate_names_are_rejected(schema):
    with pytest.raises(ValueError, match="Multiple parameter specifications"):
        schema.add_parameter(_component(InputParameter, (), name="discount_rate"))


def test_components_of_the_wrong_kind_are_rejected(schema):
    with pytest.raises(TypeError, match="it is not a GenericVariable"):
        schema.add_variable(_component(InputParameter, ()))


def test_owner_must_be_an_element_type(schema):
    with pytest.raises(TypeError, match="must be 'energy_system' or one of"):
        schema.add_variable(_component(GenericVariable, ()), owner=SetNodes)


def test_unknown_component_has_no_owner():
    with pytest.raises(KeyError, match="is not a component of this model"):
        ComponentRegistry().owner_of(_component(GenericVariable, ()))


def test_removed_lists_name_the_replacement():
    with pytest.raises(AttributeError, match=r"model_schema\.add_parameter"):
        _ = Technology.own_parameters

"""Tests for collecting the components of the element types in ModelBuilder."""

from types import SimpleNamespace
from typing import Any

import pytest

from zen_garden.model.builder import ModelBuilder
from zen_garden.model.component.parameter.parameter import InputParameter


def _parameter(name: str) -> type[InputParameter]:
    return type(
        f"_Parameter_{name}",
        (InputParameter,),
        {
            "name": name,
            "doc": "Test.",
            "symbol": "p",
            "indices": (),
            "unit_category": {},
        },
    )


def _element(name: str, *, always_construct: bool = True, **components) -> type:
    return type(name, (), {"always_construct": always_construct, **components})


def _builder(*element_classes: type, configured: tuple[type, ...] = ()) -> ModelBuilder:
    registry = SimpleNamespace(
        all_names_of_elements=lambda element_class: (
            ["element"] if element_class in configured else []
        )
    )
    # Light stand-ins for the real context objects.
    context: dict[str, Any] = {
        "model_schema": SimpleNamespace(element_classes_ordered=element_classes),
        "element_registry": registry,
        "network_topology": None,
        "time_steps": None,
        "optimization_model": None,
    }
    return ModelBuilder(**context)


def test_components_are_collected_in_declared_order_with_their_owner():
    first, second, third = (_parameter(name) for name in ("p_a", "p_b", "p_c"))
    base = _element("Base", own_parameters=[first, second])
    other = _element("Other", own_parameters=[third])
    builder = _builder(base, other)

    builder._collect()

    assert builder._components["parameters"] == [first, second, third]
    assert builder.element_class_of(second) is base
    assert builder.element_class_of(third) is other


def test_optional_element_types_without_elements_are_skipped():
    parameter = _parameter("p_optional")
    optional = _element("Optional", always_construct=False, own_parameters=[parameter])

    unconfigured = _builder(optional)
    unconfigured._collect()
    assert unconfigured._components["parameters"] == []
    with pytest.raises(KeyError, match="is not declared by an element type"):
        unconfigured.element_class_of(parameter)

    configured = _builder(optional, configured=(optional,))
    configured._collect()
    assert configured._components["parameters"] == [parameter]


def test_duplicate_names_across_element_types_are_rejected():
    builder = _builder(
        _element("First", own_parameters=[_parameter("p_duplicate")]),
        _element("Second", own_parameters=[_parameter("p_duplicate")]),
    )

    with pytest.raises(ValueError, match="Multiple parameter specifications"):
        builder._collect()


def test_components_listed_under_the_wrong_kind_are_rejected():
    builder = _builder(_element("Wrong", variables=[_parameter("p_not_a_variable")]))

    with pytest.raises(TypeError, match=r"Wrong\.variables is not a GenericVariable"):
        builder._collect()

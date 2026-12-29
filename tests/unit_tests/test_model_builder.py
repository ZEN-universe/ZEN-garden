"""Tests for collecting the components of the model schema in ModelBuilder."""

from typing import Any

import pytest

from zen_garden import ModelSchema
from zen_garden.config import Config
from zen_garden.input.input_data import ElementId, LoadedInputData
from zen_garden.model.builder import ModelBuilder
from zen_garden.model.component.set.technology.set_retrofitting_technologies import (
    SetRetrofittingTechnologies,
)
from zen_garden.model.component_registry import COMPONENT_KINDS


@pytest.fixture
def schema() -> ModelSchema:
    return ModelSchema(Config())


def _builder(schema: ModelSchema, *elements: ElementId) -> ModelBuilder:
    """Return a builder for a model with these elements."""
    input_data = LoadedInputData()
    for element in elements:
        input_data.add_element(element)
    # Light stand-ins for the real context objects.
    context: dict[str, Any] = {
        "model_schema": schema,
        "input_data": input_data,
        "horizon_state": None,
        "unit_converter": None,
        "network_topology": None,
        "time_steps": None,
        "optimization_model": None,
    }
    return ModelBuilder(**context)


def test_all_components_are_collected_in_the_order_of_the_schema(schema):
    builder = _builder(schema, ElementId("dac", SetRetrofittingTechnologies))

    builder._collect()

    for kind in COMPONENT_KINDS:
        assert builder._components[kind] == list(schema.components.of_kind(kind))
    assert len(builder._masks) == len(set(builder._masks)) > 0


def test_only_retrofitting_components_are_skipped_without_elements(schema):
    builder = _builder(schema)

    builder._collect()

    for kind in COMPONENT_KINDS:
        skipped = [
            component
            for component in schema.components.of_kind(kind)
            if component not in builder._components[kind]
        ]
        assert skipped == [
            component
            for component in schema.components.of_kind(kind)
            if schema.components.owner_of(component) is SetRetrofittingTechnologies
        ]

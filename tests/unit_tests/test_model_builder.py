"""Tests for collecting the components of the model schema in ModelBuilder."""

from types import SimpleNamespace
from typing import Any

import pytest

from zen_garden import ModelSchema
from zen_garden.config import Config
from zen_garden.model.builder import ModelBuilder
from zen_garden.model.component_registry import COMPONENT_KINDS
from zen_garden.model.element import (
    ELEMENT_TYPE_CLASSES,
    EnergySystem,
    RetrofittingTechnology,
)

ALL_ELEMENT_CLASSES = (EnergySystem, *ELEMENT_TYPE_CLASSES.values())


@pytest.fixture
def schema() -> ModelSchema:
    return ModelSchema(Config())


def _builder(schema: ModelSchema, configured: tuple[type, ...]) -> ModelBuilder:
    """Return a builder for a model with elements of the configured classes."""
    registry = SimpleNamespace(
        all_names_of_elements=lambda element_class: (
            ["element"] if element_class in configured else []
        )
    )
    # Light stand-ins for the real context objects.
    context: dict[str, Any] = {
        "model_schema": schema,
        "element_registry": registry,
        "network_topology": None,
        "time_steps": None,
        "optimization_model": None,
    }
    return ModelBuilder(**context)


def test_all_components_are_collected_in_the_order_of_the_schema(schema):
    builder = _builder(schema, ALL_ELEMENT_CLASSES)

    builder._collect()

    for kind in COMPONENT_KINDS:
        assert builder._components[kind] == list(schema.components.of_kind(kind))
    assert len(builder._masks) == len(set(builder._masks)) > 0


def test_only_retrofitting_components_are_skipped_without_elements(schema):
    builder = _builder(schema, configured=())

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
            if schema.element_class_of(component) is RetrofittingTechnology
        ]

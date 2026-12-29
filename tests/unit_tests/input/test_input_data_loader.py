"""Tests for loading the input data of all elements."""

from pathlib import Path

import pytest

from zen_garden import ModelSchema
from zen_garden.config import Config
from zen_garden.input.input_data import ENERGY_SYSTEM_ELEMENT, LoadedInputData
from zen_garden.model.component.set.energy_system import SetCarriers
from zen_garden.model.component.set.technology import (
    SetConversionTechnologies,
    SetRetrofittingTechnologies,
)
from zen_garden.optimization_workflow import OptimizationWorkflow

FIXTURES = Path(__file__).parents[2] / "end_to_end" / "fixtures"


@pytest.fixture(scope="module")
def data() -> LoadedInputData:
    """Return the loaded data of a dataset with a retrofitting technology."""
    config = Config.from_file(
        FIXTURES / "config.yaml", dataset_path=FIXTURES / "test_7a"
    )
    workflow = OptimizationWorkflow(ModelSchema(config), {})
    workflow.load_data()
    return workflow.loaded_input_data


def test_elements_are_ordered_by_type_then_name(data):
    """Technologies come first because the carriers follow from them."""
    types = [element.type for element in data.elements]

    assert data.elements[0] == ENERGY_SYSTEM_ELEMENT
    assert types.index(SetConversionTechnologies) < types.index(
        SetRetrofittingTechnologies
    )
    assert types[-1] is SetCarriers
    assert len(set(data.elements)) == len(data.elements)
    for element_type in set(types):
        names = [e.name for e in data.elements if e.type == element_type]
        assert names == sorted(names)


def test_a_retrofitting_technology_is_loaded_once_with_its_own_type(data):
    [retrofitting] = data.elements_of(SetRetrofittingTechnologies)

    assert [e for e in data.elements if e.name == retrofitting.name] == [retrofitting]
    [base_technology] = data.retrofit_base_technology[retrofitting.name]
    assert data.get_element(base_technology, SetConversionTechnologies)
    # it also has the parameters of all conversion technologies
    values = data.values[retrofitting] | data.time_series[retrofitting]
    assert {"retrofit_flow_coupling_factor", "capex_specific_conversion"} <= set(values)


def test_only_the_used_carriers_are_loaded(data):
    used = {
        carrier
        for carriers in (*data.input_carrier.values(), *data.output_carrier.values())
        for carrier in carriers
    } | {carrier for [carrier] in data.reference_carrier.values()}

    assert {carrier.name for carrier in data.elements_of(SetCarriers)} == used

"""Tests for the containers of the input data."""

import pytest

from zen_garden.input.input_data import (
    ENERGY_SYSTEM_ELEMENT,
    ElementId,
    LoadedInputData,
)
from zen_garden.model.component.set.energy_system.set_carriers import SetCarriers
from zen_garden.model.component.set.energy_system.set_technologies import (
    SetTechnologies,
)
from zen_garden.model.component.set.technology.set_conversion_technologies import (
    SetConversionTechnologies,
)
from zen_garden.model.component.set.technology.set_retrofitting_technologies import (
    SetRetrofittingTechnologies,
)
from zen_garden.model.component.set.technology.set_storage_technologies import (
    SetStorageTechnologies,
)

BOILER = ElementId("boiler", SetConversionTechnologies)
CAPTURE = ElementId("capture", SetRetrofittingTechnologies)
HYDROGEN_STORAGE = ElementId("hydrogen", SetStorageTechnologies)
HYDROGEN = ElementId("hydrogen", SetCarriers)


@pytest.fixture
def data() -> LoadedInputData:
    data = LoadedInputData()
    for element in (
        ENERGY_SYSTEM_ELEMENT,
        BOILER,
        CAPTURE,
        HYDROGEN_STORAGE,
        HYDROGEN,
    ):
        data.add_element(element)
    return data


def test_elements_of_a_type_include_its_subtypes_in_loading_order(data):
    assert data.elements_of(SetTechnologies) == [BOILER, CAPTURE, HYDROGEN_STORAGE]
    assert data.elements_of(SetConversionTechnologies) == [BOILER, CAPTURE]
    assert data.elements_of(SetRetrofittingTechnologies) == [CAPTURE]
    assert data.elements_of("energy_system") == [ENERGY_SYSTEM_ELEMENT]


def test_a_carrier_and_a_technology_can_have_the_same_name(data):
    data.units[HYDROGEN]["demand"] = "GW"

    assert data.units[HYDROGEN_STORAGE] == {}
    assert data.get_element("hydrogen", SetCarriers) == HYDROGEN
    assert data.get_element("hydrogen", SetTechnologies) == HYDROGEN_STORAGE
    assert data.find_element("hydrogen") == HYDROGEN_STORAGE


def test_unknown_elements(data):
    assert data.find_element("boilr") is None
    with pytest.raises(KeyError, match="'boiler' is not part of the model"):
        data.get_element("boiler", SetCarriers)

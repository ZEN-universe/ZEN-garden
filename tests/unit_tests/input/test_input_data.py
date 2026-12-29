"""Tests for the containers of the input data."""

from types import SimpleNamespace
from typing import Any

import numpy as np
import pandas as pd
import pytest

from zen_garden.config import Config
from zen_garden.input.input_data import (
    ENERGY_SYSTEM_ELEMENT,
    ElementId,
    LoadedInputData,
    PreparedInputData,
)
from zen_garden.input.time_series_aggregation import TimeSeriesAggregation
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


def test_prepared_data_has_no_full_resolution_time_series(data):
    data.values[BOILER]["lifetime"] = 20
    data.values[BOILER]["capacity_existing"] = 5
    data.time_series[BOILER] = {"max_load": pd.Series([1.0]), "conversion_factor": None}

    prepared = PreparedInputData.from_loaded(data, exclude={"capacity_existing"})

    # a parameter without data stays known as such
    assert prepared.values[BOILER] == {"lifetime": 20, "conversion_factor": None}
    assert not hasattr(prepared, "time_series")
    assert data.values[BOILER] == {"lifetime": 20, "capacity_existing": 5}


def test_time_series_are_ordered_by_element_then_parameter(data):
    """The order of the columns can influence the clustering."""
    hours = pd.MultiIndex.from_product([["CH"], range(4)], names=["node", "time"])
    series = pd.Series(np.arange(4.0), index=hours)
    data.time_series[HYDROGEN] = {"demand": series.copy(), "availability": series * 2}
    data.time_series[BOILER] = {"min_load": series * 3, "max_load": series * 4}
    context: dict[str, Any] = {
        "model_schema": SimpleNamespace(config=Config(), set_hours=range(4)),
        "time_steps": None,
        "attribute_data_loader": None,
    }
    aggregation = TimeSeriesAggregation(**context)
    aggregation.input_data = data
    aggregation.excluded_ts = []

    aggregation.select_ts_of_all_elements()

    assert [column[:2] for column in aggregation.df_ts_raw.columns] == [
        ("boiler", "min_load"),
        ("boiler", "max_load"),
        ("hydrogen", "demand"),
        ("hydrogen", "availability"),
    ]

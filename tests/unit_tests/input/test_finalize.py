"""Tests for the transformations after all parameters are loaded."""

import numpy as np
import pandas as pd
import pytest

from zen_garden.config import System
from zen_garden.input.finalize import finalize_input_data
from zen_garden.input.input_data import (
    ENERGY_SYSTEM_ELEMENT,
    ElementId,
    LoadedInputData,
)
from zen_garden.model.component.set.technology import (
    SetConversionTechnologies,
    SetStorageTechnologies,
    SetTransportTechnologies,
)

BOILER = ElementId("boiler", SetConversionTechnologies)
STORAGE = ElementId("storage", SetStorageTechnologies)
PIPELINE = ElementId("pipeline", SetTransportTechnologies)
nan = np.nan


def _by_id(a: list[float], b: list[float]) -> pd.Series:
    """Return values of two locations with two existing capacities each."""
    return pd.Series([*a, *b], index=pd.MultiIndex.from_product([["A", "B"], [0, 1]]))


@pytest.fixture
def data() -> LoadedInputData:
    data = LoadedInputData()
    for element in (ENERGY_SYSTEM_ELEMENT, BOILER, STORAGE, PIPELINE):
        data.add_element(element)
    data.values[ENERGY_SYSTEM_ELEMENT] = {
        "carbon_emissions_annual_limit": pd.Series([8.0])
    }
    capacity = _by_id([1, 0], [2, 3])
    # The second index level of the costs is the year. The first year counts.
    costs = _by_id([10, 99], [20, 99])
    data.values[BOILER] = {
        "capacity_existing": capacity,
        "capex_specific_conversion": costs,
        "opex_specific_variable": costs,
    }
    data.values[STORAGE] = {
        "capacity_existing": capacity,
        "capacity_existing_energy": capacity * 2,
        "capex_specific_storage": costs,
        "capex_specific_storage_energy": costs * 2,
    }
    data.values[PIPELINE] = {
        "capacity_existing": capacity,
        "capex_specific_transport": costs,
        "capex_per_distance_transport": _by_id([2, 99], [4, 99]),
        "distance": pd.Series([100.0, 200.0], index=["A", "B"]),
    }
    return data


def _finalize(data: LoadedInputData, double_capex_transport: bool = False) -> None:
    """Finalize the data for a model of half a year."""
    finalize_input_data(
        data,
        System(
            unaggregated_time_steps_per_year=12,
            total_hours_per_year=24,
            double_capex_transport=double_capex_transport,
        ),
    )


def test_annual_values_are_scaled_to_the_modeled_fraction_of_a_year(data):
    _finalize(data)

    limit = data.values[ENERGY_SYSTEM_ELEMENT]["carbon_emissions_annual_limit"]
    assert limit.tolist() == [4]
    values = data.values[BOILER]
    assert values["capex_specific_conversion"].tolist() == [5, 49.5, 10, 49.5]
    # costs per produced energy are not annual
    assert values["opex_specific_variable"].tolist() == [10, 99, 20, 99]


def test_capex_of_existing_capacity_uses_the_scaled_costs_of_the_first_year(data):
    _finalize(data)

    assert data.values[BOILER]["capex_capacity_existing"].tolist() == [5, 0, 20, 30]
    storage = data.values[STORAGE]
    assert storage["capex_capacity_existing"].tolist() == [5, 0, 20, 30]
    assert storage["capex_capacity_existing_energy"].tolist() == [20, 0, 80, 120]


@pytest.mark.parametrize(
    ("double_capex", "expected"),
    [(False, [5, 0, 20, 30]), (True, [5 + 100, 0, 20 + 400, 30 + 400])],
)
def test_transport_capex_can_include_the_distance(data, double_capex, expected):
    _finalize(data, double_capex_transport=double_capex)

    capex = data.values[PIPELINE]["capex_capacity_existing"]
    assert capex.tolist() == expected


def test_transport_without_any_capex_has_no_capex(data):
    data.values[PIPELINE] |= {
        "capex_specific_transport": _by_id([nan, nan], [20, 99]),
        "capex_per_distance_transport": _by_id([nan, nan], [4, 99]),
    }

    _finalize(data)

    capex = data.values[PIPELINE]["capex_capacity_existing"]
    assert capex.tolist() == [0, 0, 20, 30]

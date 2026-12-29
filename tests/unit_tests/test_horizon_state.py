"""Tests for the values that one rolling-horizon step passes on to the next."""

import pandas as pd
import pytest

from zen_garden.input.input_data import (
    ENERGY_SYSTEM_ELEMENT,
    ElementId,
    LoadedInputData,
    PreparedInputData,
)
from zen_garden.model.component.set.technology.set_storage_technologies import (
    SetStorageTechnologies,
)
from zen_garden.model.horizon_state import HORIZON_PARAMETERS, HorizonState

STORAGE = ElementId("storage", SetStorageTechnologies)
LIFETIME = 10


def _by_id(*values: float) -> pd.Series:
    """Return values of two nodes with one existing capacity each."""
    index = pd.MultiIndex.from_product([["CH", "DE"], [0]], names=["node", "id"])
    return pd.Series(values, index=index)


def _by_year(ch: list[float], de: list[float]) -> pd.DataFrame:
    """Return a solution of three years for two nodes."""
    return pd.DataFrame([ch, de], index=["CH", "DE"], columns=[0, 1, 2])


def _table(series: pd.Series) -> list[list[float]]:
    """Return the values by node (rows) and identifier or year."""
    return series.unstack().to_numpy().tolist()


@pytest.fixture
def loaded() -> LoadedInputData:
    loaded = LoadedInputData()
    loaded.add_element(ENERGY_SYSTEM_ELEMENT)
    loaded.add_element(STORAGE)
    loaded.existing_capacity_ids["storage"] = [0]
    loaded.values[ENERGY_SYSTEM_ELEMENT] = {"carbon_emissions_cumulative_existing": 5.0}
    years = pd.MultiIndex.from_product([["CH", "DE"], [0, 1, 2]])
    loaded.values[STORAGE] = {"lifetime": pd.Series([LIFETIME])}
    for suffix in ("", "_energy"):
        loaded.values[STORAGE] |= {
            "capacity_existing" + suffix: _by_id(4.0, 0.0),
            "capex_capacity_existing" + suffix: _by_id(40.0, 0.0),
            "capacity_investment_existing" + suffix: pd.Series(0.0, index=years),
        }
    loaded.values[STORAGE]["lifetime_existing"] = _by_id(7, 1)
    return loaded


@pytest.fixture
def state(loaded) -> HorizonState:
    return HorizonState.initial(loaded, interval_between_years=2)


def test_each_value_is_in_one_place(loaded, state):
    prepared = PreparedInputData.from_loaded(loaded, exclude=HORIZON_PARAMETERS)

    for element in loaded.elements:
        assert not prepared.values[element].keys() & state.values[element].keys()
        assert (
            prepared.values[element].keys() | state.values[element].keys()
            == loaded.values[element].keys()
        )


def test_built_capacity_is_existing_capacity_in_the_next_step(loaded, state):
    state.add_capacity_addition(
        STORAGE,
        LIFETIME,
        [0],
        capacity_addition=_by_year([1, 8, 8], [2, 8, 8]),
        capex=_by_year([10, 80, 80], [20, 80, 80]),
        capacity_addition_energy=_by_year([3, 8, 8], [4, 8, 8]),
        capex_energy=_by_year([30, 80, 80], [40, 80, 80]),
    )

    values = state.values[STORAGE]
    assert list(state.existing_capacity_ids["storage"]) == [0, 1]
    # one step of two years later; a remaining lifetime is never negative
    assert _table(values["lifetime_existing"]) == [[5, 8], [0, 8]]
    assert _table(values["capacity_existing"]) == [[4, 1], [0, 2]]
    assert _table(values["capex_capacity_existing"]) == [[40, 10], [0, 20]]
    assert _table(values["capacity_existing_energy"]) == [[4, 3], [0, 4]]
    assert _table(values["capex_capacity_existing_energy"]) == [[40, 30], [0, 40]]
    # the loaded data is not changed
    assert _table(loaded.values[STORAGE]["lifetime_existing"]) == [[7], [1]]
    assert loaded.existing_capacity_ids["storage"] == [0]


def test_every_year_of_the_decision_horizon_gets_its_own_identifier(state):
    addition = _by_year([1, 2, 8], [0, 0, 8])

    state.add_capacity_addition(STORAGE, LIFETIME, [0, 1], addition, addition * 10)

    values = state.values[STORAGE]
    assert list(state.existing_capacity_ids["storage"]) == [0, 1, 2]
    assert _table(values["lifetime_existing"]) == [[3, 6, 8], [0, 6, 8]]
    assert _table(values["capacity_existing"]) == [[4, 1, 2], [0, 0, 0]]


def test_existing_capacity_gets_older_if_nothing_is_built(state):
    nothing = _by_year([0, 8, 8], [0, 8, 8])

    state.add_capacity_addition(
        STORAGE, LIFETIME, [0], nothing, nothing, nothing, nothing
    )

    assert state.existing_capacity_ids["storage"] == [0]
    assert _table(state.values[STORAGE]["lifetime_existing"]) == [[5], [0]]
    assert _table(state.values[STORAGE]["capacity_existing"]) == [[4], [0]]


def test_energy_capacity_alone_also_adds_an_existing_capacity(state):
    nothing = _by_year([0, 0, 0], [0, 0, 0])
    energy = _by_year([3, 0, 0], [0, 0, 0])

    state.add_capacity_addition(
        STORAGE, LIFETIME, [0], nothing, nothing, energy, energy * 10
    )

    assert list(state.existing_capacity_ids["storage"]) == [0, 1]
    assert _table(state.values[STORAGE]["capacity_existing"]) == [[4, 0], [0, 0]]
    assert _table(state.values[STORAGE]["capacity_existing_energy"]) == [[4, 3], [0, 0]]


def test_investments_are_kept_by_year(state):
    state.add_capacity_investment(
        STORAGE,
        [1],
        capacity_investment=_by_year([8, 1, 8], [8, float("nan"), 8]),
        capacity_investment_energy=_by_year([8, 3, 8], [8, 4, 8]),
    )

    values = state.values[STORAGE]
    assert _table(values["capacity_investment_existing"]) == [[0, 1, 0], [0, 0, 0]]
    assert _table(values["capacity_investment_existing_energy"]) == [
        [0, 3, 0],
        [0, 4, 0],
    ]


def test_emissions_continue_until_the_next_modeled_year(state):
    state.set_cumulative_emissions(cumulative=20.0, annual=3.0)

    values = state.values[ENERGY_SYSTEM_ELEMENT]
    assert values["carbon_emissions_cumulative_existing"] == 23.0

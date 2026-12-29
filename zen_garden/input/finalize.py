"""Transformations of the loaded data that need several parameters."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

from zen_garden.input.input_data import ENERGY_SYSTEM_ELEMENT
from zen_garden.model.component.set.energy_system.set_technologies import (
    SetTechnologies,
)
from zen_garden.model.component.set.technology.set_storage_technologies import (
    SetStorageTechnologies,
)
from zen_garden.model.component.set.technology.set_transport_technologies import (
    SetTransportTechnologies,
)

if TYPE_CHECKING:
    from zen_garden.config import System
    from zen_garden.input.input_data import LoadedInputData

ANNUAL_COSTS = (
    "opex_specific_fixed",
    "opex_specific_fixed_energy",
    "capex_specific_conversion",
    "capex_specific_storage",
    "capex_specific_storage_energy",
    "capex_specific_transport",
    "capex_per_distance_transport",
)
"""Parameters that are scaled to the modeled fraction of a year."""


def finalize_input_data(data: LoadedInputData, system: System) -> None:
    """Scale annual values and calculate the capex of existing capacities.

    Annual costs and emission limits are scaled to the modeled fraction of a year.
    The outstanding capex of the existing capacities is calculated from the scaled
    costs.

    Args:
        data: The loaded data of all elements, which is changed.
        system: The system configuration.
    """
    fraction_year = (
        system.unaggregated_time_steps_per_year / system.total_hours_per_year
    )
    energy_system = data.values[ENERGY_SYSTEM_ELEMENT]
    energy_system["carbon_emissions_annual_limit"] = (
        energy_system["carbon_emissions_annual_limit"] * fraction_year
    )
    for technology in data.elements_of(SetTechnologies):
        values = data.values[technology]
        for name in ANNUAL_COSTS:
            if name in values:
                values[name] = values[name] * fraction_year
        if technology.type is SetTransportTechnologies:
            values["capex_capacity_existing"] = _capex_of_transport(
                values, system.double_capex_transport
            )
        elif technology.type is SetStorageTechnologies:
            for suffix in ("", "_energy"):
                values["capex_capacity_existing" + suffix] = _capex_of_storage(
                    values["capacity_existing" + suffix],
                    values["capex_specific_storage" + suffix],
                )
        else:
            values["capex_capacity_existing"] = _capex_of_conversion(
                values["capacity_existing"], values["capex_specific_conversion"]
            )


def _capex_of_conversion(capacity: pd.Series, capex_specific: pd.Series) -> pd.Series:
    """Return the capex of existing conversion capacities, 0 without capacity."""
    capex = _first_value_per_location(capex_specific, capacity.index)
    values = capacity.to_numpy(dtype=float)
    return pd.Series(np.where(values == 0, 0.0, capex * values), index=capacity.index)


def _capex_of_storage(capacity: pd.Series, capex_specific: pd.Series) -> pd.Series:
    """Return the capex of existing storage power or energy capacities."""
    capex = _first_value_per_location(capex_specific, capacity.index)
    return pd.Series(capex * capacity.to_numpy(dtype=float), index=capacity.index)


def _capex_of_transport(values: dict[str, Any], double_capex: bool) -> pd.Series:
    """Return the capex of existing transport capacities.

    With ``double_capex``, the capex per distance is added where there is a
    capacity. The capex is 0 if neither capex is defined.
    """
    index = values["capacity_existing"].index
    capacity = values["capacity_existing"].to_numpy(dtype=float)
    specific = _first_value_per_location(values["capex_specific_transport"], index)
    per_distance = _first_value_per_location(
        values["capex_per_distance_transport"], index
    )
    capex = specific * capacity
    if double_capex:
        distance = _first_value_per_location(values["distance"], index)
        capex = np.where(capacity != 0, capex + per_distance * distance, capex)
    capex = np.where(np.isnan(specific) & np.isnan(per_distance), 0.0, capex)
    return pd.Series(capex, index=index)


def _first_value_per_location(series: pd.Series, index: pd.Index) -> np.ndarray:
    """Return the first value of ``series`` for the location of each index entry.

    The location is the first level of both indices.
    """
    locations = index.get_level_values(0)
    first_level = series.index.get_level_values(0)
    is_first = ~first_level.duplicated()
    first_values = pd.Series(series.to_numpy()[is_first], index=first_level[is_first])
    missing = pd.Index(locations).difference(first_values.index)
    if len(missing) > 0:
        raise KeyError(f"Locations {list(missing)} not in index of {series.name}")
    return first_values.reindex(locations).to_numpy()

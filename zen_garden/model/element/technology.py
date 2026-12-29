"""Class defining technologies."""

import logging
from typing import cast

import pandas as pd

from zen_garden.model.element.element import Element

logger = logging.getLogger(__name__)


class Technology(Element):
    """Defines parameters, variables and constraints holding for all technologies."""

    # set label
    label = "set_technologies"
    location_type: str | None = None

    def initialize_reference_carrier(self):
        """Retrieves and stores information on reference."""
        self.input_data.reference_carrier[self.name] = cast(
            list[str],
            self.element_data_loader.extract_carriers(carrier_type="reference_carrier"),
        )
        self.model_schema.set_technology_of_carrier(self.name, self.reference_carrier)

    def prepare_input_data(self) -> None:
        """Load the vintage set needed by existing-capacity parameters."""
        self.input_data.existing_capacity_ids[self.name] = (
            self.element_data_loader.extract_set_technologies_existing()
        )

    def finalize_input_data(self) -> None:
        """Annualize costs and calculate outstanding existing-capacity CAPEX."""
        fraction_year = self.calculate_fraction_of_year()
        annualized_attributes = (
            "opex_specific_fixed",
            "opex_specific_fixed_energy",
            "capex_specific_conversion",
            "capex_specific_storage",
            "capex_specific_storage_energy",
            "capex_specific_transport",
            "capex_per_distance_transport",
        )
        for attribute in annualized_attributes:
            if attribute in self.values:
                self.values[attribute] = self.values[attribute] * fraction_year

        self.values["capex_capacity_existing"] = (
            self.calculate_capex_of_capacities_existing()
        )
        if "capacity_existing_energy" in self.values:
            self.values["capex_capacity_existing_energy"] = (
                self.calculate_capex_of_capacities_existing(storage_energy=True)
            )

    def calculate_capex_of_capacities_existing(self, storage_energy=False):
        """This method calculates the annualized capex of the existing capacities.

        :param storage_energy: boolean if energy storage
        :return: capex of existing capacities
        """
        capacities_existing = (
            self.capacity_existing_energy if storage_energy else self.capacity_existing
        )
        return self.calculate_capex_of_capacities(
            capacities_existing, storage_energy=storage_energy
        )

    def calculate_capex_of_capacities(self, capacities, storage_energy=False):
        """Calculates the capex of all existing capacities at once.

        Child classes override this with a vectorized calculation. This fallback
        evaluates calculate_capex_of_single_capacity row by row.

        :param capacities: existing capacities indexed by location and
            technology vintage
        :param storage_energy: boolean if energy capacity or power capacity
        :return: capex of existing capacities
        """
        kwargs = {"storage_energy": True} if storage_energy else {}
        return capacities.to_frame().apply(
            lambda _capacity_existing: self.calculate_capex_of_single_capacity(
                _capacity_existing.squeeze(), _capacity_existing.name, **kwargs
            ),
            axis=1,
        )

    def calculate_capex_of_single_capacity(self, capacity, index, **kwargs):
        """Calculates annualized capex of existing capacity, implemented in child class.

        :param args: arguments
        """
        raise NotImplementedError

    @staticmethod
    def _first_value_per_location(series, locations):
        """Vectorized equivalent of ``series[location].iloc[0]`` per location.

        :param series: series whose first index level is the location
        :param locations: locations for which the first value is returned
        :return: numpy array with the first value of each location
        """
        first_level = series.index.get_level_values(0)
        is_first = ~first_level.duplicated()
        first_values = pd.Series(
            series.to_numpy()[is_first], index=first_level[is_first]
        )
        missing = pd.Index(locations).difference(first_values.index)
        if len(missing) > 0:
            raise KeyError(f"Locations {list(missing)} not in index of {series.name}")
        return first_values.reindex(locations).to_numpy()

    def calculate_fraction_of_year(self):
        """Calculate fraction of year."""
        # only account for fraction of year
        fraction_year = (
            self.config.system.unaggregated_time_steps_per_year
            / self.config.system.total_hours_per_year
        )
        return fraction_year

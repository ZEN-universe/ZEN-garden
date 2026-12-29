"""Energy-system element definition."""

from pathlib import Path

import pandas as pd

from zen_garden.model.element.element import Element


class EnergySystem(Element):
    """Class defining a standard energy system."""

    name = "EnergySystem"
    label = "energy_system"
    singleton = True
    carbon_emissions_annual_limit: pd.Series
    weight_representative_hours: pd.Series | None
    duration_representative_hours_storage: pd.Series | None

    def _initialize(self) -> None:
        """Initialize values populated during time-series processing."""
        self.weight_representative_hours = None
        self.duration_representative_hours_storage = None

    def _get_input_path(self) -> Path:
        """Return the singleton energy-system input folder."""
        return Path(self.dataset_path_resolver.folder_of_set(self.label))

    def finalize_input_data(self) -> None:
        """Scale annual emissions limits to the modeled fraction of a year."""
        fraction_year = (
            self.config.system.unaggregated_time_steps_per_year
            / self.config.system.total_hours_per_year
        )
        self.carbon_emissions_annual_limit *= fraction_year

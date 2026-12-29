"""Energy-system element definition."""

from pathlib import Path

from zen_garden.model.element.element import Element


class EnergySystem(Element):
    """Class defining a standard energy system."""

    name = "EnergySystem"
    label = "energy_system"

    def _get_input_path(self) -> Path:
        """Return the singleton energy-system input folder."""
        return Path(self.dataset_path_resolver.folder_of_set(self.label))

    def finalize_input_data(self) -> None:
        """Scale annual emissions limits to the modeled fraction of a year."""
        fraction_year = (
            self.config.system.unaggregated_time_steps_per_year
            / self.config.system.total_hours_per_year
        )
        self.values["carbon_emissions_annual_limit"] *= fraction_year

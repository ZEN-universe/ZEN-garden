from zen_garden.model.component.parameter.parameter import (
    InputParameter,
    ParameterInputData,
)
from zen_garden.model.component.parameter.transport_technology.distance import Distance
from zen_garden.model.component.set.energy_system import SetLocation, SetTechnologies


class CarbonIntensityTechnology(InputParameter):
    """Carbon intensity of each technology."""

    name = "carbon_intensity_technology"
    symbol = r"\varepsilon^{\mathrm{op}}"
    indices = (SetTechnologies, SetLocation)
    doc = "Parameter which specifies the carbon intensity of each technology."
    unit_category = {"emissions": 1, "energy_quantity": -1}
    dependencies = (Distance,)

    @classmethod
    def get_input_data(cls, loader):
        """Load carbon intensity after all transport distances are available."""
        data = super().get_input_data(loader)
        assert data is not None
        unit = data.units["unit_in_base_units"].units
        if loader.location_type == "set_edges" and ("/ kilometer" in str(unit)):
            value = loader.extract_input_data(
                cls.name,
                index_sets=["set_edges"],
                unit_category={
                    "emissions": 1,
                    "energy_quantity": -1,
                    "distance": -1,
                },
            )
            return ParameterInputData(
                value * loader.values["distance"], loader.units[cls.name]
            )
        return data

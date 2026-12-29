from zen_garden.model.component.parameter.parameter import (
    InputParameter,
    ParameterInputData,
)
from zen_garden.model.component.parameter.transport_technology.distance import Distance
from zen_garden.model.component.set.energy_system import (
    SetLocation,
    SetTechnologies,
    SetYears,
)


class OpexSpecificFixed(InputParameter):
    """Fixed annual specific opex."""

    name = "opex_specific_fixed"
    symbol = r"\kappa^{\mathrm{op,fix}}"
    indices = (SetTechnologies, SetLocation, SetYears)
    doc = "Parameter which specifies the fixed annual specific opex."
    unit_category = {"money": 1, "energy_quantity": -1, "time": 1}
    dependencies = (Distance,)

    @classmethod
    def get_input_data(cls, loader):
        """Load fixed opex, including transport inputs specified per distance."""
        if loader.location_type != "set_edges":
            return super().get_input_data(loader)

        attributes = loader.attribute_dict
        indices = ["set_edges", "set_years"]
        if "opex_specific_fixed_per_distance" in attributes:
            per_distance = loader.extract_input_data(
                "opex_specific_fixed_per_distance",
                indices,
                {
                    "money": 1,
                    "distance": -1,
                    "energy_quantity": -1,
                    "time": 1,
                },
            )
            value = per_distance * loader.values["distance"]
        elif cls.name in attributes:
            value = loader.extract_input_data(cls.name, indices, cls.unit_category)
        else:
            raise AttributeError(
                f"The transport technology {loader.element.name} has neither "
                "opex_specific_fixed_per_distance nor opex_specific_fixed attribute."
            )
        return ParameterInputData(value, loader.units.get(cls.name))

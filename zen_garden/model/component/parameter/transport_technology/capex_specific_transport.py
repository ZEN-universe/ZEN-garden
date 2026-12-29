from zen_garden.model.component.parameter.parameter import (
    InputParameter,
    ParameterInputData,
)
from zen_garden.model.component.parameter.transport_technology.distance import Distance
from zen_garden.model.component.set.energy_system import SetEdges, SetYears
from zen_garden.model.component.set.technology import SetTransportTechnologies


class CapexSpecificTransport(InputParameter):
    """Capex per capacity unit."""

    name = "capex_specific_transport"
    symbol = r"\kappa^{\mathrm{cap,fix}}"
    indices = (SetTransportTechnologies, SetEdges, SetYears)
    doc = "Capex per unit for transport technologies."
    unit_category = {"money": 1, "energy_quantity": -1, "time": 1}
    dependencies = (Distance,)

    @classmethod
    def get_input_data(cls, loader):
        """Load either specific or distance-based transport capex."""
        attributes = loader.attribute_dict
        indices = ["set_edges", "set_years"]
        specific_units = {"money": 1, "energy_quantity": -1, "time": 1}
        distance_units = {"money": 1, "distance": -1}

        if loader.config.system.double_capex_transport:
            specific = loader.extract_input_data(
                "capex_specific_transport", indices, specific_units
            )
            loader.extract_input_data(
                "capex_per_distance_transport", indices, distance_units
            )
        elif "capex_per_distance_transport" in attributes:
            per_distance_input = loader.extract_input_data(
                "capex_per_distance_transport",
                indices,
                {
                    "money": 1,
                    "distance": -1,
                    "energy_quantity": -1,
                    "time": 1,
                },
            )
            specific = per_distance_input * loader.values["distance"]
        elif "capex_specific_transport" in attributes:
            specific = loader.extract_input_data(
                "capex_specific_transport", indices, specific_units
            )
        else:
            raise AttributeError(
                f"The transport technology {loader.element.name} has neither "
                "capex_per_distance_transport nor capex_specific_transport attribute."
            )

        return ParameterInputData(specific, loader.units.get(cls.name))

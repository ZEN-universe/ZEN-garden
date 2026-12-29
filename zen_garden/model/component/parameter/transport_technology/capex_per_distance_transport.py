from zen_garden.model.component.parameter.parameter import (
    InputParameter,
    ParameterInputData,
)
from zen_garden.model.component.parameter.transport_technology.capex_specific_transport import (  # noqa: E501
    CapexSpecificTransport,
)
from zen_garden.model.component.set.energy_system import SetEdges, SetYears
from zen_garden.model.component.set.technology import SetTransportTechnologies


class CapexPerDistanceTransport(InputParameter):
    """Capex per distance."""

    name = "capex_per_distance_transport"
    symbol = r"\kappa^{\mathrm{cap,dist}}"
    indices = (SetTransportTechnologies, SetEdges, SetYears)
    doc = "Capex per distance for transport technologies."
    unit_category = {"money": 1, "distance": -1}
    dependencies = (CapexSpecificTransport,)

    @classmethod
    def get_input_data(cls, loader):
        """Return the explicit distance CAPEX or zero when it is folded in."""
        indices = ["set_edges", "set_years"]
        if loader.config.system.double_capex_transport:
            value = loader.extract_input_data(cls.name, indices, cls.unit_category)
        else:
            value = loader.values["capex_specific_transport"] * 0.0
        return ParameterInputData(value, loader.units.get(cls.name))

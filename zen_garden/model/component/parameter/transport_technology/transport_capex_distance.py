from zen_garden.elements.energy_system.sets import SetEdges, SetYears
from zen_garden.elements.technology.sets import SetTransportTechnologies
from zen_garden.elements.transport_technology.parameters.capex_per_distance_transport import (  # noqa: E501
    CapexPerDistanceTransport,
)
from zen_garden.elements.transport_technology.parameters.distance import Distance
from zen_garden.model.component.parameter.parameter import (
    InputParameter,
    ParameterInputData,
)


class TransportCapexDistance(InputParameter):
    """Distance-dependent capex contribution of a transport technology.

    Product of the transport distance and the specific capex per distance;
    computed during preprocessing rather than loaded from input data.
    """

    name = "transport_capex_distance"
    symbol = r"k^{\mathrm{dist}}"
    indices = (SetTransportTechnologies, SetEdges, SetYears)
    doc = "Distance-dependent capital cost for installing a transport technology."
    unit_category = {"money": 1}
    dependencies = (Distance, CapexPerDistanceTransport)

    @classmethod
    def get_input_data(cls, element):
        """Compute distance * capex_per_distance_transport for this element."""
        value = element.capex_per_distance_transport * element.distance
        return ParameterInputData(value, None)

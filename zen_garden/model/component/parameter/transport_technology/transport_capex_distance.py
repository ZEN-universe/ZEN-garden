from zen_garden.model.component.parameter.parameter import (
    InputParameter,
    ParameterInputData,
)
from zen_garden.model.component.parameter.transport_technology.capex_per_distance_transport import (  # noqa: E501
    CapexPerDistanceTransport,
)
from zen_garden.model.component.parameter.transport_technology.distance import Distance
from zen_garden.model.component.set.energy_system import SetEdges, SetYears
from zen_garden.model.component.set.technology import SetTransportTechnologies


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
    def get_input_data(cls, loader):
        """Compute distance * capex_per_distance_transport for this element."""
        value = (
            loader.values["capex_per_distance_transport"] * loader.values["distance"]
        )
        return ParameterInputData(value, None)

from zen_garden.model.component.parameter.parameter import InputParameter
from zen_garden.model.component.set.energy_system import SetEdges
from zen_garden.model.component.set.technology import SetTransportTechnologies


class Distance(InputParameter):
    """Distance between nodes."""

    name = "distance"
    symbol = r"d^{\mathrm{dist}}"
    indices = (SetTransportTechnologies, SetEdges)
    doc = "Distance between two nodes for transport technologies."
    unit_category = {"distance": 1}

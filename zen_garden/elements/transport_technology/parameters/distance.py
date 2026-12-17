from zen_garden.elements.energy_system.sets import SetEdges
from zen_garden.elements.technology.sets import SetTransportTechnologies
from zen_garden.model.component.parameter.parameter import InputParameter


class Distance(InputParameter):
    """Distance between nodes."""

    name = "distance"
    symbol = r"d^{\mathrm{dist}}"
    indices = (SetTransportTechnologies, SetEdges)
    doc = "Distance between two nodes for transport technologies."
    unit_category = {"distance": 1}

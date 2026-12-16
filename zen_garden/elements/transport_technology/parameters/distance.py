from zen_garden.elements.energy_system.sets import SetEdges
from zen_garden.elements.technology.sets import SetTransportTechnologies
from zen_garden.model.component_types.parameter import GenericParameter


class Distance(GenericParameter):
    """Distance between nodes."""

    name = "distance"
    symbol = r"d^{\mathrm{dist}}"
    indices = (SetTransportTechnologies, SetEdges)
    doc = "Distance between two nodes for transport technologies."
    unit_category = {"distance": 1}

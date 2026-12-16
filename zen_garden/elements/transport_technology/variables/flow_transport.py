from zen_garden.elements.technology.masks import PowerOperationMask
from zen_garden.elements.technology.variables.capacity import Capacity
from zen_garden.elements.transport_technology.masks import FiniteTransportRouteMask
from zen_garden.model.component_types.variable import GenericVariable


class FlowTransport(GenericVariable):
    """Variable for carrier flow through transport technology."""

    name = "flow_transport"
    symbol = r"F^{\mathrm{trans}}"
    indices = (
        "set_transport_technologies",
        "set_edges",
        "set_years",
        "set_representative_hours",
    )
    doc = "Carrier flow through a transport technology."
    unit_category = {"energy_quantity": 1, "time": -1}
    masks = (PowerOperationMask, FiniteTransportRouteMask)
    mask_default_value = 0.0

    @classmethod
    def get_bounds(cls, m):
        """Bound the flow by the bounds of the capacity in every hour."""
        capacity = m.var(Capacity, restrict=True)
        return capacity.lower, capacity.upper

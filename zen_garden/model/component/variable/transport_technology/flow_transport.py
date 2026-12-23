from zen_garden.model.component.mask.technology import PowerOperationMask
from zen_garden.model.component.mask.transport_technology import (
    FiniteTransportRouteMask,
)
from zen_garden.model.component.set.energy_system import (
    SetEdges,
    SetRepresentativeHours,
    SetYears,
)
from zen_garden.model.component.set.technology import SetTransportTechnologies
from zen_garden.model.component.variable.technology.capacity import Capacity
from zen_garden.model.component.variable.variable import GenericVariable
from zen_garden.model.model_view import ModelViewProtocol


class FlowTransport(GenericVariable):
    """Variable for carrier flow through transport technology."""

    name = "flow_transport"
    symbol = r"F^{\mathrm{trans}}"
    indices = (
        SetTransportTechnologies,
        SetEdges,
        SetYears,
        SetRepresentativeHours,
    )
    doc = "Carrier flow through a transport technology."
    unit_category = {"energy_quantity": 1, "time": -1}
    masks = (PowerOperationMask, FiniteTransportRouteMask)
    mask_default_value = 0.0

    @classmethod
    def get_bounds(cls, m: ModelViewProtocol):
        """Bound the flow by the bounds of the capacity in every hour."""
        capacity = m.var(Capacity, restrict=True)
        return capacity.lower, capacity.upper

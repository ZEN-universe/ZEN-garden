from zen_garden.elements.energy_system.sets import (
    SetEdges,
    SetRepresentativeHours,
    SetYears,
)
from zen_garden.elements.technology.masks import PowerOperationMask
from zen_garden.elements.technology.sets import SetTransportTechnologies
from zen_garden.elements.transport_technology.masks import FiniteTransportRouteMask
from zen_garden.elements.transport_technology.parameters.transport_loss_factor import (
    TransportLossFactor,
)
from zen_garden.elements.transport_technology.variables.flow_transport import (
    FlowTransport,
)
from zen_garden.model.component.expression.expression import GenericExpression


class FlowTransportLoss(GenericExpression):
    """Hourly carrier flow lost along a transport edge."""

    name = "flow_transport_loss"
    symbol = r"F^{\mathrm{loss}}"
    unit_category = {"energy_quantity": 1, "time": -1}
    indices = (
        SetTransportTechnologies,
        SetEdges,
        SetYears,
        SetRepresentativeHours,
    )
    masks = (PowerOperationMask, FiniteTransportRouteMask)
    mask_default_value = 0.0
    formulation = r"\sym{transport_loss_factor} \, \sym{flow_transport}"

    @staticmethod
    def define(m):
        return m.param(TransportLossFactor) * m.var(FlowTransport)

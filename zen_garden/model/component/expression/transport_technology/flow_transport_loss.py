from zen_garden.model.component.expression.expression import GenericExpression
from zen_garden.model.component.mask.technology import PowerOperationMask
from zen_garden.model.component.mask.transport_technology import (
    FiniteTransportRouteMask,
)
from zen_garden.model.component.parameter.transport_technology.transport_loss_factor import (  # noqa: E501
    TransportLossFactor,
)
from zen_garden.model.component.set.energy_system import (
    SetEdges,
    SetRepresentativeHours,
    SetYears,
)
from zen_garden.model.component.set.technology import SetTransportTechnologies
from zen_garden.model.component.variable.transport_technology.flow_transport import (
    FlowTransport,
)
from zen_garden.model.model_view import ModelViewProtocol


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
    def define(m: ModelViewProtocol):
        return m.param(TransportLossFactor) * m.var(FlowTransport)

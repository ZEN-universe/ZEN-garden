from zen_garden.model.component.constraint.constraint import GenericConstraint
from zen_garden.model.component.mask.technology import PowerOperationMask
from zen_garden.model.component.mask.transport_technology import (
    FiniteTransportRouteMask,
)
from zen_garden.model.component.parameter.technology.max_load import MaxLoad
from zen_garden.model.component.set.energy_system import (
    SetEdges,
    SetRepresentativeHours,
    SetYears,
)
from zen_garden.model.component.set.technology import SetTransportTechnologies
from zen_garden.model.component.variable.technology.capacity import Capacity
from zen_garden.model.component.variable.transport_technology.flow_transport import (
    FlowTransport,
)
from zen_garden.model.model_view import ModelViewProtocol


class CapacityFactorTransportConstraint(GenericConstraint):
    """Limit the transport flow to the installed capacity times the maximum load."""

    name = "constraint_capacity_factor_transport"
    indices = (
        SetTransportTechnologies,
        SetEdges,
        SetYears,
        SetRepresentativeHours,
    )
    masks = (PowerOperationMask, FiniteTransportRouteMask)
    formulation = (
        r"\sym{flow_transport} \le \sym[h,e,y,r]{max_load} \, \sym[h,e,y]{capacity}"
    )

    @staticmethod
    def define(m: ModelViewProtocol):
        available = m.param(MaxLoad, restrict=True) * m.var(Capacity, restrict=True)
        return available - m.var(FlowTransport) >= 0

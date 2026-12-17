from zen_garden.elements.energy_system.sets import (
    SetEdges,
    SetRepresentativeHours,
    SetYears,
)
from zen_garden.elements.technology.masks import PowerOperationMask
from zen_garden.elements.technology.parameters.max_load import MaxLoad
from zen_garden.elements.technology.sets import SetTransportTechnologies
from zen_garden.elements.technology.variables.capacity import Capacity
from zen_garden.elements.transport_technology.masks import FiniteTransportRouteMask
from zen_garden.elements.transport_technology.variables.flow_transport import (
    FlowTransport,
)
from zen_garden.model.component.constraint.constraint import GenericConstraint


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
    def define(m):
        available = m.param(MaxLoad, restrict=True) * m.var(Capacity, restrict=True)
        return available - m.var(FlowTransport) >= 0

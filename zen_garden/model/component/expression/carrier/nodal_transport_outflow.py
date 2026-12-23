"""Transport outflow by carrier and node."""

from linopy.expressions import LinearExpression

from zen_garden.model.component.expression.expression import GenericExpression
from zen_garden.model.component.set.energy_system import (
    SetNodes,
    SetRepresentativeHours,
    SetYears,
)
from zen_garden.model.component.set.energy_system.relation_edge_node import (
    RelationEdgeStartNode,
)
from zen_garden.model.component.set.energy_system.set_carriers import SetCarriers
from zen_garden.model.component.set.technology.relation_technology_reference_carrier import (  # noqa: E501
    RelationTechnologyReferenceCarrier,
)
from zen_garden.model.component.variable.carrier.flow_import import FlowImport
from zen_garden.model.component.variable.transport_technology.flow_transport import (
    FlowTransport,
)
from zen_garden.model.model_view import ModelViewProtocol


class NodalTransportOutflow(GenericExpression):
    """Aggregate outgoing transport flow."""

    name = "nodal_transport_outflow"
    symbol = r"F^{\mathrm{trans,out}}"
    unit_category = {"energy_quantity": 1, "time": -1}
    indices = (
        SetCarriers,
        SetNodes,
        SetYears,
        SetRepresentativeHours,
    )
    formulation = (
        r"\sum_{\idx{set_transport_technologies} \in"
        r" \set{set_transport_technologies}:\,"
        r" c^{\mathrm{ref}}_{\idx{set_transport_technologies}} = \idx{set_carriers}}"
        r" \sum_{\idx{set_edges} \in \set{set_edges}:\, \idx{set_edges}"
        r" \text{ starts at } \idx{set_nodes}}"
        r" \sym{flow_transport}"
    )

    @staticmethod
    def define(m: ModelViewProtocol):
        flow = m.var(FlowTransport)
        if flow.size == 0:
            # No transport technologies: an expression without terms on the
            # carrier grid.
            return LinearExpression(m.template(FlowImport), flow.model)
        carrier_mask = m.relation(
            RelationTechnologyReferenceCarrier,
            dimensions=("set_transport_technologies", SetCarriers),
        ).reindex(
            {SetCarriers.name: m.sets[SetCarriers].coordinate_values},
            fill_value=False,
        )
        valid_flow = carrier_mask & m.relation(RelationEdgeStartNode)
        return (
            flow.where(valid_flow)
            .to_linexpr()
            .sum(["set_transport_technologies", "set_edges"])
        )

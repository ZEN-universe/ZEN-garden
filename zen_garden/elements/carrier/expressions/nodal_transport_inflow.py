"""Net transport inflow by carrier and node."""

from linopy.expressions import LinearExpression

from zen_garden.elements.carrier.variables.flow_import import FlowImport
from zen_garden.elements.energy_system.sets import (
    SetNodes,
    SetRepresentativeHours,
    SetYears,
)
from zen_garden.elements.energy_system.sets.relation_edge_node import (
    RelationEdgeEndNode,
)
from zen_garden.elements.energy_system.sets.set_carriers import SetCarriers
from zen_garden.elements.technology.sets.relation_technology_reference_carrier import (  # noqa: E501
    RelationTechnologyReferenceCarrier,
)
from zen_garden.elements.transport_technology.expressions.flow_transport_loss import (
    FlowTransportLoss,
)
from zen_garden.elements.transport_technology.variables.flow_transport import (
    FlowTransport,
)
from zen_garden.model.component_types.expression import GenericExpression


class NodalTransportInflow(GenericExpression):
    """Aggregate incoming transport flow after losses."""

    name = "nodal_transport_inflow"
    symbol = r"F^{\mathrm{trans,in}}"
    unit_category = {"energy_quantity": 1, "time": -1}
    indices = (
        SetCarriers,
        SetNodes,
        SetYears,
        SetRepresentativeHours,
    )
    dependencies = (FlowTransportLoss,)
    formulation = (
        r"\sum_{\idx{set_transport_technologies} \in"
        r" \set{set_transport_technologies}:\,"
        r" c^{\mathrm{ref}}_{\idx{set_transport_technologies}} = \idx{set_carriers}}"
        r" \sum_{\idx{set_edges} \in \set{set_edges}:\, \idx{set_edges}"
        r" \text{ ends at } \idx{set_nodes}}"
        r" \left( \sym{flow_transport} - \sym{flow_transport_loss} \right)"
    )

    @staticmethod
    def define(m):
        flow = m.var(FlowTransport)
        # The loss is skipped when there are no transport technologies.
        loss = m.expr(FlowTransportLoss, default=0)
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
        valid_flow = carrier_mask & m.relation(RelationEdgeEndNode)
        return (
            (flow - loss)
            .where(valid_flow)
            .sum(["set_transport_technologies", "set_edges"])
        )

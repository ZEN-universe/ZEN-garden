"""Annual cost of carrier trading and demand shedding."""

from zen_garden.model.component.expression.carrier.cost_carrier import CostCarrier
from zen_garden.model.component.expression.carrier.cost_shed_demand import (
    CostShedDemand,
)
from zen_garden.model.component.expression.expression import GenericExpression
from zen_garden.model.component.parameter.energy_system.weight_representative_hours import (  # noqa: E501
    WeightRepresentativeHours,
)
from zen_garden.model.component.set.energy_system import SetYears
from zen_garden.model.model_view import ModelViewProtocol


class AnnualCarrierCost(GenericExpression):
    """Aggregate carrier and shedding costs over carriers, nodes, and hours."""

    name = "annual_carrier_cost"
    symbol = r"C^{\mathrm{carrier,yr}}"
    unit_category = {"money": 1}
    indices = (SetYears,)
    formulation = (
        r"\sum_{\idx{set_carriers} \in \set{set_carriers}}"
        r" \sum_{\idx{set_nodes} \in \set{set_nodes}}"
        r" \sum_{\idx{set_representative_hours} \in \set{set_representative_hours}}"
        r" \sym{weight_representative_hours}"
        r" \left( \sym{cost_carrier} + \sym{cost_shed_demand} \right)"
    )

    @staticmethod
    def define(m: ModelViewProtocol):
        return (
            (m.expr(CostCarrier) + m.expr(CostShedDemand))
            * m.param(WeightRepresentativeHours)
        ).sum(["set_carriers", "set_nodes", "set_representative_hours"])

from zen_garden.elements.energy_system.expressions.net_present_cost import (
    NetPresentCost,
)
from zen_garden.model.component_types.expression import GenericExpression


class TotalCost(GenericExpression):
    """Net present cost summed over all modeled years."""

    name = "total_cost"
    symbol = r"C^{\mathrm{tot}}"
    unit_category = {"money": 1}
    indices = ()
    dependencies = (NetPresentCost,)
    formulation = r"\sum_{\idx{set_years} \in \set{set_years}} \sym{net_present_cost}"

    @staticmethod
    def define(m):
        return m.expr(NetPresentCost).sum("set_years")

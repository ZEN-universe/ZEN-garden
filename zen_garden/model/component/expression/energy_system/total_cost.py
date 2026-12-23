from zen_garden.model.component.expression.energy_system.net_present_cost import (
    NetPresentCost,
)
from zen_garden.model.component.expression.expression import GenericExpression
from zen_garden.model.model_view import ModelViewProtocol


class TotalCost(GenericExpression):
    """Net present cost summed over all modeled years."""

    name = "total_cost"
    symbol = r"C^{\mathrm{tot}}"
    unit_category = {"money": 1}
    indices = ()
    formulation = r"\sum_{\idx{set_years} \in \set{set_years}} \sym{net_present_cost}"

    @staticmethod
    def define(m: ModelViewProtocol):
        return m.expr(NetPresentCost).sum("set_years")

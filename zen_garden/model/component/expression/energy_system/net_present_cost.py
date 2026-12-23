from zen_garden.model.component.expression.energy_system.discounted_annual_system_cost import (  # noqa: E501
    DiscountedAnnualSystemCost,
)
from zen_garden.model.component.expression.expression import GenericExpression
from zen_garden.model.component.set.energy_system import SetYears
from zen_garden.model.model_view import ModelViewProtocol


class NetPresentCost(GenericExpression):
    """Discounted system cost assigned to each modeled year."""

    name = "net_present_cost"
    symbol = r"C^{\mathrm{NPC}}"
    unit_category = {"money": 1}
    indices = (SetYears,)
    formulation = r"\sym{discounted_annual_system_cost}"

    @staticmethod
    def define(m: ModelViewProtocol):
        return m.expr(DiscountedAnnualSystemCost)

from zen_garden.elements.energy_system.expressions.discounted_annual_system_cost import (  # noqa: E501
    DiscountedAnnualSystemCost,
)
from zen_garden.elements.energy_system.sets import SetYears
from zen_garden.model.component_types.expression import GenericExpression


class NetPresentCost(GenericExpression):
    """Discounted system cost assigned to each modeled year."""

    name = "net_present_cost"
    symbol = r"C^{\mathrm{NPC}}"
    unit_category = {"money": 1}
    indices = (SetYears,)
    dependencies = (DiscountedAnnualSystemCost,)
    formulation = r"\sym{discounted_annual_system_cost}"

    @staticmethod
    def define(m):
        return m.expr(DiscountedAnnualSystemCost)

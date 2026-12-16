from zen_garden.elements.energy_system.sets import SetYears
from zen_garden.elements.technology.expressions.cost_opex_yearly import CostOpexYearly
from zen_garden.model.component_types.expression import GenericExpression


class CostOpexYearlyTotal(GenericExpression):
    """Total annual operating cost across technologies and locations."""

    name = "cost_opex_yearly_total"
    symbol = r"C^{\mathrm{op,tot}}"
    unit_category = {"money": 1}
    indices = (SetYears,)
    dependencies = (CostOpexYearly,)
    formulation = (
        r"\sum_{\idx{set_technologies},\idx{set_location}} \sym{cost_opex_yearly}"
    )

    @staticmethod
    def define(m):
        return m.expr(CostOpexYearly).sum(["set_technologies", "set_location"])

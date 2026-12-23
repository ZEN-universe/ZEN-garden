from zen_garden.model.component.expression.expression import GenericExpression
from zen_garden.model.component.expression.technology.cost_opex_yearly import (
    CostOpexYearly,
)
from zen_garden.model.component.set.energy_system import SetYears
from zen_garden.model.model_view import ModelViewProtocol


class CostOpexYearlyTotal(GenericExpression):
    """Total annual operating cost across technologies and locations."""

    name = "cost_opex_yearly_total"
    symbol = r"C^{\mathrm{op,tot}}"
    unit_category = {"money": 1}
    indices = (SetYears,)
    formulation = (
        r"\sum_{\idx{set_technologies},\idx{set_location}} \sym{cost_opex_yearly}"
    )

    @staticmethod
    def define(m: ModelViewProtocol):
        return m.expr(CostOpexYearly).sum(["set_technologies", "set_location"])

from zen_garden.model.component.expression.energy_system.annual_carbon_cost import (
    AnnualCarbonCost,
)
from zen_garden.model.component.expression.expression import GenericExpression
from zen_garden.model.component.set.energy_system import SetYears
from zen_garden.model.model_view import ModelViewProtocol


class CostCarbonEmissionsTotal(GenericExpression):
    """Annual carbon-emissions and overshoot cost."""

    name = "cost_carbon_emissions_total"
    symbol = r"C^{\mathrm{CO_2,tot}}"
    unit_category = {"money": 1}
    indices = (SetYears,)
    formulation = r"\sym{annual_carbon_cost}"

    @staticmethod
    def define(m: ModelViewProtocol):
        return m.expr(AnnualCarbonCost)

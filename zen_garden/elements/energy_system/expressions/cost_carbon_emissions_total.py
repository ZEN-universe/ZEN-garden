from zen_garden.elements.energy_system.expressions.annual_carbon_cost import (
    AnnualCarbonCost,
)
from zen_garden.elements.energy_system.sets import SetYears
from zen_garden.model.component_types.expression import GenericExpression


class CostCarbonEmissionsTotal(GenericExpression):
    """Annual carbon-emissions and overshoot cost."""

    name = "cost_carbon_emissions_total"
    symbol = r"C^{\mathrm{CO_2,tot}}"
    unit_category = {"money": 1}
    indices = (SetYears,)
    dependencies = (AnnualCarbonCost,)
    formulation = r"\sym{annual_carbon_cost}"

    @staticmethod
    def define(m):
        return m.expr(AnnualCarbonCost)

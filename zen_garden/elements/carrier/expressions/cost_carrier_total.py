from zen_garden.elements.carrier.expressions.annual_carrier_cost import (
    AnnualCarrierCost,
)
from zen_garden.elements.energy_system.sets import SetYears
from zen_garden.model.component_types.expression import GenericExpression


class CostCarrierTotal(GenericExpression):
    """Annual carrier trading and demand-shedding cost."""

    name = "cost_carrier_total"
    symbol = r"C^{\mathrm{carrier,tot}}"
    unit_category = {"money": 1}
    indices = (SetYears,)
    dependencies = (AnnualCarrierCost,)
    formulation = r"\sym{annual_carrier_cost}"

    @staticmethod
    def define(m):
        return m.expr(AnnualCarrierCost)

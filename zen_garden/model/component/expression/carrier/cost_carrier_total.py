from zen_garden.model.component.expression.carrier.annual_carrier_cost import (
    AnnualCarrierCost,
)
from zen_garden.model.component.expression.expression import GenericExpression
from zen_garden.model.component.set.energy_system import SetYears
from zen_garden.model.model_view import ModelViewProtocol


class CostCarrierTotal(GenericExpression):
    """Annual carrier trading and demand-shedding cost."""

    name = "cost_carrier_total"
    symbol = r"C^{\mathrm{carrier,tot}}"
    unit_category = {"money": 1}
    indices = (SetYears,)
    formulation = r"\sym{annual_carrier_cost}"

    @staticmethod
    def define(m: ModelViewProtocol):
        return m.expr(AnnualCarrierCost)

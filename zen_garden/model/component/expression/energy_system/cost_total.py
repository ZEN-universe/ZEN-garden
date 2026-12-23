from zen_garden.model.component.expression.carrier.cost_carrier_total import (
    CostCarrierTotal,
)
from zen_garden.model.component.expression.energy_system.cost_carbon_emissions_total import (  # noqa: E501
    CostCarbonEmissionsTotal,
)
from zen_garden.model.component.expression.expression import GenericExpression
from zen_garden.model.component.expression.technology.cost_capex_yearly_total import (
    CostCapexYearlyTotal,
)
from zen_garden.model.component.expression.technology.cost_opex_yearly_total import (
    CostOpexYearlyTotal,
)
from zen_garden.model.component.set.energy_system import SetYears
from zen_garden.model.model_view import ModelViewProtocol


class CostTotal(GenericExpression):
    """Total annual system cost from CAPEX, OPEX, carriers, and emissions."""

    name = "cost_total"
    symbol = r"C^{\mathrm{ann}}"
    unit_category = {"money": 1}
    indices = (SetYears,)
    formulation = (
        r"\sym{cost_capex_yearly_total} + \sym{cost_opex_yearly_total}"
        r" + \sym{cost_carrier_total} + \sym{cost_carbon_emissions_total}"
    )

    @staticmethod
    def define(m: ModelViewProtocol):
        return (
            m.expr(CostCapexYearlyTotal)
            + m.expr(CostOpexYearlyTotal)
            + m.expr(CostCarrierTotal)
            + m.expr(CostCarbonEmissionsTotal)
        )

from zen_garden.elements.carrier.expressions.cost_carrier_total import CostCarrierTotal
from zen_garden.elements.energy_system.expressions.cost_carbon_emissions_total import (
    CostCarbonEmissionsTotal,
)
from zen_garden.elements.energy_system.sets import SetYears
from zen_garden.elements.technology.expressions.cost_capex_yearly_total import (
    CostCapexYearlyTotal,
)
from zen_garden.elements.technology.expressions.cost_opex_yearly_total import (
    CostOpexYearlyTotal,
)
from zen_garden.model.component_types.expression import GenericExpression


class CostTotal(GenericExpression):
    """Total annual system cost from CAPEX, OPEX, carriers, and emissions."""

    name = "cost_total"
    symbol = r"C^{\mathrm{ann}}"
    unit_category = {"money": 1}
    indices = (SetYears,)
    dependencies = (
        CostCapexYearlyTotal,
        CostOpexYearlyTotal,
        CostCarrierTotal,
        CostCarbonEmissionsTotal,
    )
    formulation = (
        r"\sym{cost_capex_yearly_total} + \sym{cost_opex_yearly_total}"
        r" + \sym{cost_carrier_total} + \sym{cost_carbon_emissions_total}"
    )

    @staticmethod
    def define(m):
        return (
            m.expr(CostCapexYearlyTotal)
            + m.expr(CostOpexYearlyTotal)
            + m.expr(CostCarrierTotal)
            + m.expr(CostCarbonEmissionsTotal)
        )

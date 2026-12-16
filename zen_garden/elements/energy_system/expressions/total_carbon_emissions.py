from zen_garden.elements.energy_system.expressions.carbon_emissions_cumulative import (
    CarbonEmissionsCumulative,
)
from zen_garden.elements.energy_system.sets.set_years import SetYears
from zen_garden.model.component_types.expression import GenericExpression


class TotalCarbonEmissions(GenericExpression):
    """Cumulative carbon emissions selected at the final modeled year."""

    name = "total_carbon_emissions"
    symbol = r"M^{\mathrm{tot}}"
    unit_category = {"emissions": 1}
    indices = ()
    dependencies = (CarbonEmissionsCumulative,)
    formulation = (
        r"\sym[\hat{y}]{carbon_emissions_cumulative}"
        r" \quad \text{with } \hat{y} = \max \set{set_years}"
    )

    @staticmethod
    def define(m):
        return m.expr(CarbonEmissionsCumulative).sel(set_years=m.sets[SetYears][-1])

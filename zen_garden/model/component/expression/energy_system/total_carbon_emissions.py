from zen_garden.model.component.expression.energy_system.carbon_emissions_cumulative import (  # noqa: E501
    CarbonEmissionsCumulative,
)
from zen_garden.model.component.expression.expression import GenericExpression
from zen_garden.model.component.set.energy_system.set_years import SetYears
from zen_garden.model.model_view import ModelViewProtocol


class TotalCarbonEmissions(GenericExpression):
    """Cumulative carbon emissions selected at the final modeled year."""

    name = "total_carbon_emissions"
    symbol = r"M^{\mathrm{tot}}"
    unit_category = {"emissions": 1}
    indices = ()
    formulation = (
        r"\sym[\hat{y}]{carbon_emissions_cumulative}"
        r" \quad \text{with } \hat{y} = \max \set{set_years}"
    )

    @staticmethod
    def define(m: ModelViewProtocol):
        return m.expr(CarbonEmissionsCumulative).sel(set_years=m.sets[SetYears][-1])

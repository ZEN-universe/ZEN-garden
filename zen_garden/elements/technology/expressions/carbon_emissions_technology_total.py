from zen_garden.elements.energy_system.sets import SetYears
from zen_garden.elements.technology.expressions.annual_technology_emissions import (
    AnnualTechnologyEmissions,
)
from zen_garden.model.component_types.expression import GenericExpression


class CarbonEmissionsTechnologyTotal(GenericExpression):
    """Total annual operating emissions of all technologies."""

    name = "carbon_emissions_technology_total"
    symbol = r"M^{\mathrm{tech,tot}}"
    unit_category = {"emissions": 1}
    indices = (SetYears,)
    dependencies = (AnnualTechnologyEmissions,)
    formulation = r"\sym{annual_technology_emissions}"

    @staticmethod
    def define(m):
        return m.expr(AnnualTechnologyEmissions)

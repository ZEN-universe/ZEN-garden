from zen_garden.model.component.expression.expression import GenericExpression
from zen_garden.model.component.expression.technology.annual_technology_emissions import (  # noqa: E501
    AnnualTechnologyEmissions,
)
from zen_garden.model.component.set.energy_system import SetYears
from zen_garden.model.model_view import ModelViewProtocol


class CarbonEmissionsTechnologyTotal(GenericExpression):
    """Total annual operating emissions of all technologies."""

    name = "carbon_emissions_technology_total"
    symbol = r"M^{\mathrm{tech,tot}}"
    unit_category = {"emissions": 1}
    indices = (SetYears,)
    formulation = r"\sym{annual_technology_emissions}"

    @staticmethod
    def define(m: ModelViewProtocol):
        return m.expr(AnnualTechnologyEmissions)

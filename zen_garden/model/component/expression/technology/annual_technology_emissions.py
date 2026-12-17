"""Annual operating emissions from technologies."""

from zen_garden.model.component.expression.expression import GenericExpression
from zen_garden.model.component.expression.technology.carbon_emissions_technology import (  # noqa: E501
    CarbonEmissionsTechnology,
)
from zen_garden.model.component.parameter.energy_system.weight_representative_hours import (  # noqa: E501
    WeightRepresentativeHours,
)
from zen_garden.model.component.set.energy_system import SetYears
from zen_garden.model.model_view import ModelViewProtocol


class AnnualTechnologyEmissions(GenericExpression):
    """Technology emissions summed over technologies, locations and hours."""

    name = "annual_technology_emissions"
    symbol = r"M^{\mathrm{tech,yr}}"
    unit_category = {"emissions": 1}
    indices = (SetYears,)
    formulation = (
        r"\sum_{\idx{set_technologies},\idx{set_location},"
        r"\idx{set_representative_hours}} \sym{weight_representative_hours} \, "
        r"\sym{carbon_emissions_technology}"
    )

    @staticmethod
    def define(m: ModelViewProtocol):
        return (
            m.expr(CarbonEmissionsTechnology) * m.param(WeightRepresentativeHours)
        ).sum(["set_technologies", "set_location", "set_representative_hours"])

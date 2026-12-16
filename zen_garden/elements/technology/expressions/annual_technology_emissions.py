"""Annual operating emissions from technologies."""

from zen_garden.elements.energy_system.parameters.weight_representative_hours import (
    WeightRepresentativeHours,
)
from zen_garden.elements.energy_system.sets import SetYears
from zen_garden.elements.technology.expressions.carbon_emissions_technology import (
    CarbonEmissionsTechnology,
)
from zen_garden.model.component_types.expression import GenericExpression


class AnnualTechnologyEmissions(GenericExpression):
    """Technology emissions summed over technologies, locations and hours."""

    name = "annual_technology_emissions"
    symbol = r"M^{\mathrm{tech,yr}}"
    unit_category = {"emissions": 1}
    indices = (SetYears,)
    dependencies = (CarbonEmissionsTechnology,)
    formulation = (
        r"\sum_{\idx{set_technologies},\idx{set_location},"
        r"\idx{set_representative_hours}} \sym{weight_representative_hours} \, "
        r"\sym{carbon_emissions_technology}"
    )

    @staticmethod
    def define(m):
        return (
            m.expr(CarbonEmissionsTechnology) * m.param(WeightRepresentativeHours)
        ).sum(["set_technologies", "set_location", "set_representative_hours"])

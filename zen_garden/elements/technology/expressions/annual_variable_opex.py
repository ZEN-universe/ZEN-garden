"""Annual variable operating expenditure."""

from zen_garden.elements.energy_system.parameters.weight_representative_hours import (
    WeightRepresentativeHours,
)
from zen_garden.elements.energy_system.sets import (
    SetLocation,
    SetTechnologies,
    SetYears,
)
from zen_garden.elements.technology.expressions.cost_opex_variable import (
    CostOpexVariable,
)
from zen_garden.model.component_types.expression import GenericExpression


class AnnualVariableOpex(GenericExpression):
    """Variable OPEX weighted and summed over the representative hours."""

    name = "annual_variable_opex"
    symbol = r"C^{\mathrm{op,var,yr}}"
    unit_category = {"money": 1}
    indices = (SetTechnologies, SetLocation, SetYears)
    dependencies = (CostOpexVariable,)
    formulation = (
        r"\sum_{\idx{set_representative_hours}} \sym{weight_representative_hours}"
        r" \, \sym{cost_opex_variable}"
    )

    @staticmethod
    def define(m):
        return (m.expr(CostOpexVariable) * m.param(WeightRepresentativeHours)).sum(
            "set_representative_hours"
        )

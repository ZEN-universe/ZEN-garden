"""Annual variable operating expenditure."""

from zen_garden.model.component.expression.expression import GenericExpression
from zen_garden.model.component.expression.technology.cost_opex_variable import (
    CostOpexVariable,
)
from zen_garden.model.component.parameter.energy_system.weight_representative_hours import (  # noqa: E501
    WeightRepresentativeHours,
)
from zen_garden.model.component.set.energy_system import (
    SetLocation,
    SetTechnologies,
    SetYears,
)
from zen_garden.model.model_view import ModelViewProtocol


class AnnualVariableOpex(GenericExpression):
    """Variable OPEX weighted and summed over the representative hours."""

    name = "annual_variable_opex"
    symbol = r"C^{\mathrm{op,var,yr}}"
    unit_category = {"money": 1}
    indices = (SetTechnologies, SetLocation, SetYears)
    formulation = (
        r"\sum_{\idx{set_representative_hours}} \sym{weight_representative_hours}"
        r" \, \sym{cost_opex_variable}"
    )

    @staticmethod
    def define(m: ModelViewProtocol):
        return (m.expr(CostOpexVariable) * m.param(WeightRepresentativeHours)).sum(
            "set_representative_hours"
        )

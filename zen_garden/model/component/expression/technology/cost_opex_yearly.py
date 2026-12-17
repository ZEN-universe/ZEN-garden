from zen_garden.model.component.expression.expression import GenericExpression
from zen_garden.model.component.expression.technology.annual_fixed_opex import (
    AnnualFixedOpex,
)
from zen_garden.model.component.expression.technology.annual_variable_opex import (
    AnnualVariableOpex,
)
from zen_garden.model.component.mask.technology import CapacityAnyTypeMask
from zen_garden.model.component.set.energy_system import (
    SetLocation,
    SetTechnologies,
    SetYears,
)
from zen_garden.model.model_view import ModelViewProtocol


class CostOpexYearly(GenericExpression):
    """Annual fixed and variable operating cost by technology and location."""

    name = "cost_opex_yearly"
    symbol = r"C^{\mathrm{op}}"
    unit_category = {"money": 1}
    indices = (SetTechnologies, SetLocation, SetYears)
    masks = (CapacityAnyTypeMask,)
    mask_default_value = 0.0
    formulation = r"\sym{annual_variable_opex} + \sym{annual_fixed_opex}"

    @staticmethod
    def define(m: ModelViewProtocol):
        return m.expr(AnnualVariableOpex) + m.expr(AnnualFixedOpex)

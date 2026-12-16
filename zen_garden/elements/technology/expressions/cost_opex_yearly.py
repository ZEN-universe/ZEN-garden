from zen_garden.elements.energy_system.sets import (
    SetLocation,
    SetTechnologies,
    SetYears,
)
from zen_garden.elements.technology.expressions.annual_fixed_opex import AnnualFixedOpex
from zen_garden.elements.technology.expressions.annual_variable_opex import (
    AnnualVariableOpex,
)
from zen_garden.elements.technology.masks import CapacityAnyTypeMask
from zen_garden.model.component_types.expression import GenericExpression


class CostOpexYearly(GenericExpression):
    """Annual fixed and variable operating cost by technology and location."""

    name = "cost_opex_yearly"
    symbol = r"C^{\mathrm{op}}"
    unit_category = {"money": 1}
    indices = (SetTechnologies, SetLocation, SetYears)
    dependencies = (AnnualVariableOpex, AnnualFixedOpex)
    masks = (CapacityAnyTypeMask,)
    mask_default_value = 0.0
    formulation = r"\sym{annual_variable_opex} + \sym{annual_fixed_opex}"

    @staticmethod
    def define(m):
        return m.expr(AnnualVariableOpex) + m.expr(AnnualFixedOpex)

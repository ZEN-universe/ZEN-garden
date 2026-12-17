from zen_garden.elements.energy_system.expressions.carbon_emissions_annual import (
    CarbonEmissionsAnnual,
)
from zen_garden.elements.energy_system.parameters.carbon_emissions_annual_limit import (
    CarbonEmissionsAnnualLimit,
)
from zen_garden.elements.energy_system.sets import SetYears
from zen_garden.elements.energy_system.variables.carbon_emissions_annual_overshoot import (  # noqa: E501
    CarbonEmissionsAnnualOvershoot,
)
from zen_garden.model.component.constraint.constraint import GenericConstraint


class CarbonEmissionsAnnualLimitConstraint(GenericConstraint):
    """Limit annual carbon emissions, less their overshoot, to the annual limit."""

    name = "constraint_carbon_emissions_annual_limit"
    indices = (SetYears,)
    formulation = (
        r"\sym{carbon_emissions_annual} - \sym{carbon_emissions_annual_overshoot}"
        r" \le \sym{carbon_emissions_annual_limit}"
    )

    @staticmethod
    def define(m):
        lhs = m.expr(CarbonEmissionsAnnual) - m.var(CarbonEmissionsAnnualOvershoot)
        return lhs <= m.param(CarbonEmissionsAnnualLimit)

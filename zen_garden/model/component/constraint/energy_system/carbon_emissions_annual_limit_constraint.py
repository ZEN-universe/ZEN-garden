from zen_garden.model.component.constraint.constraint import GenericConstraint
from zen_garden.model.component.expression.energy_system.carbon_emissions_annual import (  # noqa: E501
    CarbonEmissionsAnnual,
)
from zen_garden.model.component.parameter.energy_system.carbon_emissions_annual_limit import (  # noqa: E501
    CarbonEmissionsAnnualLimit,
)
from zen_garden.model.component.set.energy_system import SetYears
from zen_garden.model.component.variable.energy_system.carbon_emissions_annual_overshoot import (  # noqa: E501
    CarbonEmissionsAnnualOvershoot,
)
from zen_garden.model.model_view import ModelViewProtocol


class CarbonEmissionsAnnualLimitConstraint(GenericConstraint):
    """Limit annual carbon emissions, less their overshoot, to the annual limit."""

    name = "constraint_carbon_emissions_annual_limit"
    indices = (SetYears,)
    formulation = (
        r"\sym{carbon_emissions_annual} - \sym{carbon_emissions_annual_overshoot}"
        r" \le \sym{carbon_emissions_annual_limit}"
    )

    @staticmethod
    def define(m: ModelViewProtocol):
        lhs = m.expr(CarbonEmissionsAnnual) - m.var(CarbonEmissionsAnnualOvershoot)
        return lhs <= m.param(CarbonEmissionsAnnualLimit)

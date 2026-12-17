from zen_garden.elements.energy_system.expressions.emissions_counted_toward_budget import (  # noqa: E501
    EmissionsCountedTowardBudget,
)
from zen_garden.elements.energy_system.parameters.carbon_emissions_budget import (
    CarbonEmissionsBudget,
)
from zen_garden.elements.energy_system.sets import SetYears
from zen_garden.model.component.constraint.constraint import GenericConstraint


class CarbonEmissionsBudgetConstraint(GenericConstraint):
    """Limit the emissions counted through the end of the horizon to the budget."""

    name = "constraint_carbon_emissions_budget"
    indices = (SetYears,)
    formulation = (
        r"\sym{emissions_counted_toward_budget} \le \sym{carbon_emissions_budget}"
    )

    @staticmethod
    def define(m):
        return m.expr(EmissionsCountedTowardBudget) <= m.param(CarbonEmissionsBudget)

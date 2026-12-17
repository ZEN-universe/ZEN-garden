from zen_garden.model.component.constraint.constraint import GenericConstraint
from zen_garden.model.component.expression.energy_system.emissions_counted_toward_budget import (  # noqa: E501
    EmissionsCountedTowardBudget,
)
from zen_garden.model.component.parameter.energy_system.carbon_emissions_budget import (
    CarbonEmissionsBudget,
)
from zen_garden.model.component.set.energy_system import SetYears
from zen_garden.model.model_view import ModelViewProtocol


class CarbonEmissionsBudgetConstraint(GenericConstraint):
    """Limit the emissions counted through the end of the horizon to the budget."""

    name = "constraint_carbon_emissions_budget"
    indices = (SetYears,)
    formulation = (
        r"\sym{emissions_counted_toward_budget} \le \sym{carbon_emissions_budget}"
    )

    @staticmethod
    def define(m: ModelViewProtocol):
        return m.expr(EmissionsCountedTowardBudget) <= m.param(CarbonEmissionsBudget)

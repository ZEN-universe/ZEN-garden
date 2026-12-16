import numpy as np

from zen_garden.elements.energy_system.parameters.price_carbon_emissions_budget_overshoot import (  # noqa: E501
    PriceCarbonEmissionsBudgetOvershoot,
)
from zen_garden.elements.energy_system.sets import SetYears
from zen_garden.elements.energy_system.variables.carbon_emissions_budget_overshoot import (  # noqa: E501
    CarbonEmissionsBudgetOvershoot,
)
from zen_garden.model.component_types.constraint import GenericConstraint


class CarbonEmissionsBudgetOvershootConstraint(GenericConstraint):
    """Forbid budget overshoot when its price is infinite."""

    name = "constraint_carbon_emissions_budget_overshoot"
    indices = (SetYears,)
    formulation = (
        r"\sym{carbon_emissions_budget_overshoot} = 0"
        r" \quad \text{if the budget overshoot price is infinite}"
    )

    @classmethod
    def should_construct(cls, model_constructor):
        return (
            model_constructor.optimization_model.parameters[
                PriceCarbonEmissionsBudgetOvershoot
            ]
            == np.inf
        )

    @staticmethod
    def define(m):
        return m.var(CarbonEmissionsBudgetOvershoot) == 0

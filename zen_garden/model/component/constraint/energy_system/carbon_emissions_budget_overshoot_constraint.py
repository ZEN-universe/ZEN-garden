import numpy as np

from zen_garden.model.component.constraint.constraint import GenericConstraint
from zen_garden.model.component.parameter.energy_system.price_carbon_emissions_budget_overshoot import (  # noqa: E501
    PriceCarbonEmissionsBudgetOvershoot,
)
from zen_garden.model.component.set.energy_system import SetYears
from zen_garden.model.component.variable.energy_system.carbon_emissions_budget_overshoot import (  # noqa: E501
    CarbonEmissionsBudgetOvershoot,
)
from zen_garden.model.model_view import ModelViewProtocol


class CarbonEmissionsBudgetOvershootConstraint(GenericConstraint):
    """Forbid budget overshoot when its price is infinite."""

    name = "constraint_carbon_emissions_budget_overshoot"
    indices = (SetYears,)
    formulation = (
        r"\sym{carbon_emissions_budget_overshoot} = 0"
        r" \quad \text{if the budget overshoot price is infinite}"
    )

    @classmethod
    def should_construct(cls, m: ModelViewProtocol):
        return m.param(PriceCarbonEmissionsBudgetOvershoot) == np.inf

    @staticmethod
    def define(m: ModelViewProtocol):
        return m.var(CarbonEmissionsBudgetOvershoot) == 0

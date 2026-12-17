"""Annual carbon-emissions cost."""

import numpy as np

from zen_garden.model.component.expression.energy_system.carbon_emissions_annual import (  # noqa: E501
    CarbonEmissionsAnnual,
)
from zen_garden.model.component.expression.expression import GenericExpression
from zen_garden.model.component.parameter.energy_system.price_carbon_emissions import (
    PriceCarbonEmissions,
)
from zen_garden.model.component.parameter.energy_system.price_carbon_emissions_annual_overshoot import (  # noqa: E501
    PriceCarbonEmissionsAnnualOvershoot,
)
from zen_garden.model.component.parameter.energy_system.price_carbon_emissions_budget_overshoot import (  # noqa: E501
    PriceCarbonEmissionsBudgetOvershoot,
)
from zen_garden.model.component.set.energy_system.set_years import SetYears
from zen_garden.model.component.variable.energy_system.carbon_emissions_annual_overshoot import (  # noqa: E501
    CarbonEmissionsAnnualOvershoot,
)
from zen_garden.model.component.variable.energy_system.carbon_emissions_budget_overshoot import (  # noqa: E501
    CarbonEmissionsBudgetOvershoot,
)
from zen_garden.model.model_view import ModelViewProtocol


class AnnualCarbonCost(GenericExpression):
    """Combine emissions prices and configured overshoot penalties."""

    name = "annual_carbon_cost"
    symbol = r"C^{\mathrm{CO_2}}"
    unit_category = {"money": 1}
    indices = (SetYears,)
    formulation = (
        r"\sym{price_carbon_emissions} \, \sym{carbon_emissions_annual}"
        r" + \mathbb{1}_{\idx{set_years} = \max \set{set_years}}"
        r" \, \sym{price_carbon_emissions_budget_overshoot}"
        r" \, \sym{carbon_emissions_budget_overshoot}"
        r" + \sym{price_carbon_emissions_annual_overshoot}"
        r" \, \sym{carbon_emissions_annual_overshoot}"
        r" \quad \text{(an overshoot term is omitted if its price is infinite)}"
    )

    @staticmethod
    def define(m: ModelViewProtocol):
        # Read both overshoot variables in every case; each penalty term is
        # added only if its price is finite.
        budget_overshoot = m.var(CarbonEmissionsBudgetOvershoot)
        annual_overshoot = m.var(CarbonEmissionsAnnualOvershoot)
        budget_price = m.param(PriceCarbonEmissionsBudgetOvershoot)
        annual_price = m.param(PriceCarbonEmissionsAnnualOvershoot)
        expression = m.expr(CarbonEmissionsAnnual) * m.param(PriceCarbonEmissions)
        if budget_price != np.inf:
            years = m.sets[SetYears].members.tolist()
            last_year = [year == years[-1] for year in years]
            expression += budget_overshoot.where(last_year) * budget_price.item()
        if annual_price != np.inf:
            expression += annual_overshoot * annual_price.item()
        return expression

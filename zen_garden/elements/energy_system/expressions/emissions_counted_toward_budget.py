"""Emissions quantity evaluated against the carbon budget."""

import xarray as xr

from zen_garden.elements.energy_system.expressions.carbon_emissions_annual import (
    CarbonEmissionsAnnual,
)
from zen_garden.elements.energy_system.expressions.carbon_emissions_cumulative import (
    CarbonEmissionsCumulative,
)
from zen_garden.elements.energy_system.parameters.interval_between_years import (
    IntervalBetweenYears,
)
from zen_garden.elements.energy_system.sets.set_years import SetYears
from zen_garden.elements.energy_system.sets.set_years_entire_horizon import (
    SetYearsEntireHorizon,
)
from zen_garden.elements.energy_system.variables.carbon_emissions_budget_overshoot import (  # noqa: E501
    CarbonEmissionsBudgetOvershoot,
)
from zen_garden.model.component_types.expression import GenericExpression


class EmissionsCountedTowardBudget(GenericExpression):
    """Combine cumulative, annual, and budget-overshoot emissions."""

    name = "emissions_counted_toward_budget"
    symbol = r"M^{\mathrm{bud}}"
    unit_category = {"emissions": 1}
    indices = ("set_years",)
    dependencies = (CarbonEmissionsCumulative, CarbonEmissionsAnnual)
    formulation = (
        r"\sym{carbon_emissions_cumulative} - \sym{carbon_emissions_budget_overshoot}"
        r" + \mathbb{1}_{\idx{set_years} \neq \max \set{set_years_entire_horizon}}"
        r" \left(\sym{interval_between_years} - 1\right)"
        r" \sym{carbon_emissions_annual}"
    )

    @staticmethod
    def define(m):
        # The cumulative emissions count one year of the current period; the
        # remaining years of the period are extrapolated, except in the last
        # year of the horizon.
        years = m.sets[SetYears].members.tolist()
        last_year_of_horizon = m.sets[SetYearsEntireHorizon][-1]
        not_last_year = xr.DataArray(
            [year != last_year_of_horizon for year in years],
            coords={"set_years": years},
            dims="set_years",
        )
        return (
            m.expr(CarbonEmissionsCumulative)
            - m.var(CarbonEmissionsBudgetOvershoot)
            + m.expr(CarbonEmissionsAnnual).where(not_last_year)
            * (m.param(IntervalBetweenYears) - 1)
        )

"""Discounted annual system cost."""

import pandas as pd

from zen_garden.model.component.expression.energy_system.cost_total import CostTotal
from zen_garden.model.component.expression.expression import GenericExpression
from zen_garden.model.component.parameter.energy_system.discount_rate import (
    DiscountRate,
)
from zen_garden.model.component.parameter.energy_system.interval_between_years import (
    IntervalBetweenYears,
)
from zen_garden.model.component.set.energy_system.set_years import SetYears
from zen_garden.model.component.set.energy_system.set_years_entire_horizon import (
    SetYearsEntireHorizon,
)
from zen_garden.model.model_view import ModelViewProtocol


class DiscountedAnnualSystemCost(GenericExpression):
    """Apply intra-period economic discounting to annual system cost."""

    name = "discounted_annual_system_cost"
    symbol = r"C^{\mathrm{ann,disc}}"
    unit_category = {"money": 1}
    indices = (SetYears,)
    formulation = (
        r"\sym{cost_total} \sum_{i=0}^{d_{y}-1} \left(1 + \sym{discount_rate}\right)"
        r"^{-\left(\sym{interval_between_years} \, (\idx{set_years} - y_{0})"
        r" + i\right)}"
        r" \quad \text{with } y_{0} = \min \set{set_years},\ d_{y} = 1"
        r" \text{ if } \idx{set_years} = \max \set{set_years_entire_horizon}"
        r" \text{, else } d_{y} = \sym{interval_between_years}"
    )

    @staticmethod
    def define(m: ModelViewProtocol):
        years = m.sets[SetYears].members.tolist()
        last_year_of_horizon = m.sets[SetYearsEntireHorizon][-1]
        interval_between_years = m.param(IntervalBetweenYears)
        discount_rate = m.param(DiscountRate)
        factor = pd.Series(index=years, dtype=float)
        for year in years:
            interval = 1 if year == last_year_of_horizon else interval_between_years
            factor[year] = sum(
                (1 / (1 + discount_rate))
                ** (interval_between_years * (year - years[0]) + intermediate_step)
                for intermediate_step in range(interval)
            )
        return m.expr(CostTotal) * factor

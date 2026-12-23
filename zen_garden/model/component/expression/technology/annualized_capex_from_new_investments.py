"""Annualized CAPEX attributable to modeled investments."""

import itertools

import pandas as pd

from zen_garden.model.component.algebra import (
    normalize_constant,
    transpose_linear_expression,
)
from zen_garden.model.component.expression.expression import GenericExpression
from zen_garden.model.component.expression.technology.cost_capex_overnight import (
    CostCapexOvernight,
)
from zen_garden.model.component.helper.technology.lifetime import (
    get_active_vintage_years,
)
from zen_garden.model.component.parameter.energy_system.discount_rate import (
    DiscountRate,
)
from zen_garden.model.component.parameter.technology.depreciation_time import (
    DepreciationTime,
)
from zen_garden.model.component.set.energy_system import SetLocation
from zen_garden.model.component.set.energy_system.set_technologies import (
    SetTechnologies,
)
from zen_garden.model.component.set.energy_system.set_years import SetYears
from zen_garden.model.component.variable.technology.capacity import Capacity
from zen_garden.model.model_view import ModelViewProtocol


class AnnualizedCapexFromNewInvestments(GenericExpression):
    """Annualized overnight CAPEX of the vintages that are still depreciated."""

    name = "annualized_capex_from_new_investments"
    symbol = r"C^{\mathrm{cap,inv}}"
    unit_category = {"money": 1}
    indices = (SetTechnologies, SetLocation, SetYears)
    formulation = (
        r"\alpha_{h} \sum_{y' = \max\left(y_0,\ y - \lfloor "
        r"\sym{depreciation_time} / \sym{interval_between_years} \rfloor + 1"
        r"\right)}^{y} \sym[h,p,y']{cost_capex_overnight}"
        r" \quad \text{with } \alpha_{h} = \frac{\sym{discount_rate} "
        r"(1 + \sym{discount_rate})^{\sym{depreciation_time}}}"
        r"{(1 + \sym{discount_rate})^{\sym{depreciation_time}} - 1}"
        r" \text{ (} 1 / \sym{depreciation_time} \text{ if } "
        r"\sym{discount_rate} = 0\text{) and } y_0 \text{ the first modeled year}"
    )

    @staticmethod
    def define(m: ModelViewProtocol):
        template = m.template(Capacity)
        discount_rate = m.param(DiscountRate)
        depreciation_time = m.param(DepreciationTime)
        annuity = (
            ((1 + discount_rate) ** depreciation_time * discount_rate)
            / ((1 + discount_rate) ** depreciation_time - 1)
            if discount_rate != 0
            else 1 / depreciation_time
        )
        vintages = pd.MultiIndex.from_tuples(
            [
                (technology, year, vintage)
                for technology, year in itertools.product(
                    m.sets[SetTechnologies], m.sets[SetYears]
                )
                for vintage in get_active_vintage_years(
                    m, technology, year, use_depreciation_time=True
                )
            ],
            names=["set_technologies", "set_years", "set_years_prev"],
        )
        active = pd.Series(1, index=vintages).to_xarray()
        active = active.broadcast_like(template).fillna(0)
        active = active.transpose(*template.dims, "set_years_prev")
        capex = m.expr(CostCapexOvernight).rename({"set_years": "set_years_prev"})
        capex = transpose_linear_expression(
            1 * capex.broadcast_like(active), active.dims
        )
        weighted = normalize_constant(active * annuity * capex)
        return weighted.sum("set_years_prev")

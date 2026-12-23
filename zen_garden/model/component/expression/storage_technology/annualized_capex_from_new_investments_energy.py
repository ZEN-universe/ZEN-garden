"""Annualized CAPEX from modeled storage energy investments."""

import itertools

import pandas as pd

from zen_garden.model.component.algebra import (
    normalize_constant,
    transpose_linear_expression,
)
from zen_garden.model.component.expression.expression import GenericExpression
from zen_garden.model.component.expression.storage_technology.cost_capex_overnight_energy import (  # noqa: E501
    CostCapexOvernightEnergy,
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
from zen_garden.model.component.set.energy_system import SetNodes
from zen_garden.model.component.set.energy_system.set_years import SetYears
from zen_garden.model.component.set.technology.set_storage_technologies import (
    SetStorageTechnologies,
)
from zen_garden.model.component.variable.storage_technology.capacity_energy import (
    CapacityEnergy,
)
from zen_garden.model.model_view import ModelViewProtocol


class AnnualizedCapexFromNewInvestmentsEnergy(GenericExpression):
    """Annualized CAPEX of storage energy investments still in depreciation."""

    name = "annualized_capex_from_new_investments_energy"
    symbol = r"C^{\mathrm{cap,inv,E}}"
    unit_category = {"money": 1}
    indices = (SetStorageTechnologies, SetNodes, SetYears)
    formulation = (
        r"\sum_{\tilde{y} = \max(y_0,\, y - \lfloor \sym{depreciation_time} / "
        r"\sym{interval_between_years} \rfloor + 1)}^{y} \alpha_h \, "
        r"\sym[h,n,\tilde{y}]{cost_capex_overnight_energy} "
        r"\quad \text{with } \alpha_h = "
        r"\frac{\sym{discount_rate} "
        r"(1 + \sym{discount_rate})^{\sym{depreciation_time}}}"
        r"{(1 +\sym{discount_rate})^{\sym{depreciation_time}} - 1} "
        r"\text{ if } \sym{discount_rate} \ne 0, \text{ else } "
        r"\alpha_h = 1 / \sym{depreciation_time}"
    )

    @staticmethod
    def define(m: ModelViewProtocol):
        # y_0 is the first modeled year.
        template = m.template(CapacityEnergy)
        discount_rate = m.param(DiscountRate)
        depreciation_time = m.param(DepreciationTime, restrict=True)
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
                    m.sets[SetStorageTechnologies], m.sets[SetYears]
                )
                for vintage in get_active_vintage_years(
                    m, technology, year, use_depreciation_time=True
                )
            ],
            names=["set_storage_technologies", "set_years", "set_years_prev"],
        )
        active = pd.Series(1, index=vintages).to_xarray()
        active = active.broadcast_like(template).fillna(0)
        active = active.transpose(*template.dims, "set_years_prev")
        capex = m.expr(CostCapexOvernightEnergy).rename({"set_years": "set_years_prev"})
        capex = transpose_linear_expression(
            1 * capex.broadcast_like(active), active.dims
        )
        weighted = normalize_constant(active * annuity * capex)
        return weighted.sum("set_years_prev")

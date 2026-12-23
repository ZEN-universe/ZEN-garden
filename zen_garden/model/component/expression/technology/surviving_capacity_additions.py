"""Capacity additions that remain within their technical lifetime."""

import itertools

import pandas as pd

from zen_garden.model.component.algebra import transpose_linear_expression
from zen_garden.model.component.expression.expression import GenericExpression
from zen_garden.model.component.helper.technology.lifetime import (
    get_active_vintage_years,
)
from zen_garden.model.component.set.energy_system import SetLocation
from zen_garden.model.component.set.energy_system.set_technologies import (
    SetTechnologies,
)
from zen_garden.model.component.set.energy_system.set_years import SetYears
from zen_garden.model.component.variable.technology.capacity import Capacity
from zen_garden.model.component.variable.technology.capacity_addition import (
    CapacityAddition,
)
from zen_garden.model.model_view import ModelViewProtocol


class SurvivingCapacityAdditions(GenericExpression):
    """Capacity additions of the modeled years that have not yet retired."""

    name = "surviving_capacity_additions"
    symbol = r"K^{\mathrm{surv}}"
    unit_category = {"energy_quantity": 1, "time": -1}
    indices = (SetTechnologies, SetLocation, SetYears)
    formulation = (
        r"\sum_{y' = \max\left(y_0,\ y - \lfloor \sym{lifetime} / "
        r"\sym{interval_between_years} \rfloor + 1\right)}^{y} "
        r"\sym[h,p,y']{capacity_addition}"
        r" \quad \text{with } y_0 \text{ the first modeled year}"
    )

    @staticmethod
    def define(m: ModelViewProtocol):
        template = m.template(Capacity)
        active_vintages = pd.MultiIndex.from_tuples(
            [
                (technology, year, vintage)
                for technology, year in itertools.product(
                    m.sets[SetTechnologies], m.sets[SetYears]
                )
                for vintage in get_active_vintage_years(m, technology, year)
            ],
            names=["set_technologies", "set_years", "set_years_prev"],
        )
        active = pd.Series(1, index=active_vintages).to_xarray()
        active = active.broadcast_like(template).fillna(0)
        active = active.transpose(*template.dims, "set_years_prev")
        additions = m.var(CapacityAddition).rename({"set_years": "set_years_prev"})
        additions = transpose_linear_expression(
            1 * additions.broadcast_like(active), active.dims
        )
        return (active * additions).sum("set_years_prev")

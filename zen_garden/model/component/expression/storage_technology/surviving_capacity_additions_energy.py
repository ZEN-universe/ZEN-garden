"""Storage energy-capacity additions that remain within their lifetime."""

import itertools

import pandas as pd

from zen_garden.model.component.algebra import transpose_linear_expression
from zen_garden.model.component.expression.expression import GenericExpression
from zen_garden.model.component.helper.technology.lifetime import (
    get_active_vintage_years,
)
from zen_garden.model.component.set.energy_system import SetNodes
from zen_garden.model.component.set.energy_system.set_years import SetYears
from zen_garden.model.component.set.technology.set_storage_technologies import (
    SetStorageTechnologies,
)
from zen_garden.model.component.variable.storage_technology.capacity_addition_energy import (  # noqa: E501
    CapacityAdditionEnergy,
)
from zen_garden.model.component.variable.storage_technology.capacity_energy import (
    CapacityEnergy,
)
from zen_garden.model.model_view import ModelViewProtocol


class SurvivingCapacityAdditionsEnergy(GenericExpression):
    """Sum of storage energy-capacity additions that have not retired."""

    name = "surviving_capacity_additions_energy"
    symbol = r"E^{\mathrm{surv}}"
    unit_category = {"energy_quantity": 1}
    indices = (SetStorageTechnologies, SetNodes, SetYears)
    formulation = (
        r"\sum_{\tilde{y} = \max(y_0,\, y - \lfloor \sym{lifetime} / "
        r"\sym{interval_between_years} \rfloor + 1)}^{y} "
        r"\sym[h,n,\tilde{y}]{capacity_addition_energy}"
    )

    @staticmethod
    def define(m: ModelViewProtocol):
        # y_0 is the first modeled year.
        template = m.template(CapacityEnergy)
        active_vintages = pd.MultiIndex.from_tuples(
            [
                (technology, year, vintage)
                for technology, year in itertools.product(
                    m.sets[SetStorageTechnologies],
                    m.sets[SetYears],
                )
                for vintage in get_active_vintage_years(m, technology, year)
            ],
            names=["set_storage_technologies", "set_years", "set_years_prev"],
        )
        active = pd.Series(1, index=active_vintages).to_xarray()
        active = active.broadcast_like(template).fillna(0)
        active = active.transpose(*template.dims, "set_years_prev")
        additions = m.var(CapacityAdditionEnergy).rename(
            {"set_years": "set_years_prev"}
        )
        additions = transpose_linear_expression(
            1 * additions.broadcast_like(active), active.dims
        )
        return (active * additions).sum("set_years_prev")

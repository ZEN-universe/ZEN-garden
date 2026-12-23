import itertools

import pandas as pd
import xarray as xr

from zen_garden.model.component.expression.expression import GenericExpression
from zen_garden.model.component.helper.technology.diffusion import diffusion_rate
from zen_garden.model.component.parameter.energy_system.interval_between_years import (
    IntervalBetweenYears,
)
from zen_garden.model.component.parameter.energy_system.knowledge_depreciation_rate import (  # noqa: E501
    KnowledgeDepreciationRate,
)
from zen_garden.model.component.set.energy_system import SetLocation, SetTechnologies
from zen_garden.model.component.set.energy_system.set_years import SetYears
from zen_garden.model.component.variable.technology.capacity_addition import (
    CapacityAddition,
)
from zen_garden.model.model_view import ModelViewProtocol


class CapacityGrowthFromLocalLearning(GenericExpression):
    """Capacity growth supported by depreciated additions at the same location."""

    name = "capacity_growth_from_local_learning"
    symbol = r"K^{\mathrm{diff,local}}"
    unit_category = {"energy_quantity": 1, "time": -1}
    indices = (SetTechnologies, SetLocation, SetYears)
    formulation = (
        r"\left((1 + \sym{max_diffusion_rate})^{\sym{interval_between_years}} - 1"
        r"\right) \sum_{y' \in \set{set_years}:\ y' < y} "
        r"\sym[h,p,y']{capacity_addition} \, "
        r"(1 - \sym{knowledge_depreciation_rate})^{\sym{interval_between_years} "
        r"(y - 1 - y')}"
    )

    @staticmethod
    def define(m: ModelViewProtocol):
        # Read every component up front, so that the reads are the same when
        # there is only one modeled year.
        capacity_addition = m.var(CapacityAddition)
        interval = m.param(IntervalBetweenYears)
        depreciation = m.param(KnowledgeDepreciationRate)
        rate = diffusion_rate(m)
        years = pd.MultiIndex.from_tuples(
            [
                (year, previous)
                for year, previous in itertools.product(
                    m.sets[SetYears], m.sets[SetYears]
                )
                if previous < year
            ],
            names=["set_years", "set_years_prev"],
        )
        if not len(years):
            return capacity_addition.where(xr.DataArray(False))

        factors_series = pd.Series(
            {
                (year, previous): (1 - depreciation)
                ** (interval * (year - 1 - previous))
                for year, previous in years
            }
        )
        factors_series.index.names = ["set_years", "set_years_prev"]
        previous_years = pd.Series(index=years, data=1).to_xarray().fillna(0)
        additions = capacity_addition.rename(
            {"set_years": "set_years_prev"}
        ).broadcast_like(previous_years)
        factors = factors_series.to_xarray().broadcast_like(additions.lower).fillna(0)
        return rate * (additions * factors).sum("set_years_prev")

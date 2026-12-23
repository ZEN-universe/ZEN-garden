import itertools

import pandas as pd
import xarray as xr

from zen_garden.model.component.expression.expression import GenericExpression
from zen_garden.model.component.helper.technology.diffusion import (
    storage_energy_diffusion_rate,
)
from zen_garden.model.component.parameter.energy_system.interval_between_years import (
    IntervalBetweenYears,
)
from zen_garden.model.component.parameter.energy_system.knowledge_depreciation_rate import (  # noqa: E501
    KnowledgeDepreciationRate,
)
from zen_garden.model.component.set.energy_system import SetNodes
from zen_garden.model.component.set.energy_system.set_years import SetYears
from zen_garden.model.component.set.technology import SetStorageTechnologies
from zen_garden.model.component.variable.storage_technology.capacity_addition_energy import (  # noqa: E501
    CapacityAdditionEnergy,
)
from zen_garden.model.model_view import ModelViewProtocol


class CapacityGrowthFromLocalLearningEnergy(GenericExpression):
    """Storage energy growth supported by earlier local additions."""

    name = "capacity_growth_from_local_learning_energy"
    symbol = r"E^{\mathrm{diff,local}}"
    unit_category = {"energy_quantity": 1}
    indices = (SetStorageTechnologies, SetNodes, SetYears)
    formulation = (
        r"\left((1 + \sym{max_diffusion_rate})^{\sym{interval_between_years}} - 1"
        r"\right) \sum_{\tilde{y} \in \set{set_years},\, \tilde{y} < y} "
        r"(1 - \sym{knowledge_depreciation_rate})^{\sym{interval_between_years} "
        r"(y - 1 - \tilde{y})} \, \sym[h,n,\tilde{y}]{capacity_addition_energy}"
    )

    @staticmethod
    def define(m: ModelViewProtocol):
        addition = m.var(CapacityAdditionEnergy)
        # Read every component before the early return for a single year.
        rate = storage_energy_diffusion_rate(m)
        interval = m.param(IntervalBetweenYears)
        depreciation = m.param(KnowledgeDepreciationRate)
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
            return addition.where(xr.DataArray(False))
        factors = pd.Series(
            {
                (year, previous): (1 - depreciation)
                ** (interval * (year - 1 - previous))
                for year, previous in years
            }
        )
        factors.index.names = ["set_years", "set_years_prev"]
        previous_years = pd.Series(index=years, data=1).to_xarray().fillna(0)
        additions = addition.rename({"set_years": "set_years_prev"}).broadcast_like(
            previous_years
        )
        factor_array = factors.to_xarray().broadcast_like(additions.lower).fillna(0)
        return rate * (additions * factor_array).sum("set_years_prev")

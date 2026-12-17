import itertools

import pandas as pd
import xarray as xr

from zen_garden.model.component.expression.expression import GenericExpression
from zen_garden.model.component.helper.technology.diffusion import (
    diffusion_rate,
    technology_type_mask,
)
from zen_garden.model.component.parameter.energy_system.interval_between_years import (
    IntervalBetweenYears,
)
from zen_garden.model.component.parameter.energy_system.knowledge_depreciation_rate import (  # noqa: E501
    KnowledgeDepreciationRate,
)
from zen_garden.model.component.parameter.energy_system.knowledge_spillover_rate import (  # noqa: E501
    KnowledgeSpilloverRate,
)
from zen_garden.model.component.set.energy_system import SetLocation, SetTechnologies
from zen_garden.model.component.set.energy_system.set_nodes import SetNodes
from zen_garden.model.component.set.energy_system.set_years import SetYears
from zen_garden.model.component.variable.technology.capacity_addition import (
    CapacityAddition,
)
from zen_garden.model.model_view import ModelViewProtocol


class CapacityGrowthFromSpillovers(GenericExpression):
    """Capacity growth supported by local and cross-location installation knowledge."""

    name = "capacity_growth_from_spillovers"
    symbol = r"K^{\mathrm{diff,spillover}}"
    unit_category = {"energy_quantity": 1, "time": -1}
    indices = (SetTechnologies, SetLocation, SetYears)
    formulation = (
        r"\left((1 + \sym{max_diffusion_rate})^{\sym{interval_between_years}} - 1"
        r"\right) \sum_{y' \in \set{set_years}:\ y' < y} "
        r"\left(\sym[h,p,y']{capacity_addition} + \sym{knowledge_spillover_rate} "
        r"\sum_{\idx{set_nodes} \in \set{set_nodes} \setminus \{p\}} "
        r"\sym[h,n,y']{capacity_addition}\right) "
        r"(1 - \sym{knowledge_depreciation_rate})^{\sym{interval_between_years} "
        r"(y - 1 - y')} \quad \text{spillover term only for } "
        r"h \notin \set{set_transport_technologies},\ p \in \set{set_nodes}"
    )

    @classmethod
    def should_construct(cls, m: ModelViewProtocol):
        return m.param(KnowledgeSpilloverRate) != float("inf")

    @staticmethod
    def define(m: ModelViewProtocol):
        # Read every component up front, so that the reads are the same when
        # there is only one modeled year.
        capacity_addition = m.var(CapacityAddition)
        interval = m.param(IntervalBetweenYears)
        depreciation = m.param(KnowledgeDepreciationRate)
        spillover_value = m.param(KnowledgeSpilloverRate)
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
        location_index = pd.Series(
            index=pd.MultiIndex.from_product(
                [
                    capacity_addition.coords["set_location"].values,
                    capacity_addition.coords["set_location"].values,
                ],
                names=["set_location", "set_location_temp"],
            )
        ).to_xarray()
        additions_at_nodes = (
            additions.rename({"set_location": "set_location_temp"})
            .broadcast_like(location_index)
            .sel(set_location_temp=m.sets[SetNodes])
            .sum("set_location_temp")
        )
        spillovers = additions_at_nodes - additions
        spillover_rate = xr.full_like(spillovers.const, spillover_value)
        type_mask = technology_type_mask(m)
        node_mask = capacity_addition.coords["set_location"].isin(
            list(m.sets[SetNodes])
        )
        node_mask = node_mask.reindex(
            set_location=spillover_rate.coords["set_location"], fill_value=False
        )
        knowledge = (
            additions
            + spillover_rate.where(type_mask, 0).where(node_mask, 0) * spillovers
        )
        return rate * (knowledge * factors).sum("set_years_prev")
